// Standalone V3 recognizer visual inference, portable C++17 + zlib.
// The same classifier binaries are used after lossless decoding. Host test only.
#include <zlib.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" {
void* neko_head_open(const char*);
void neko_head_close(void*);
int neko_head_top1_parallel(void*,const float*,int,int*,int);
}
namespace v3 {
constexpr int MAX_W=2048,D=120;
thread_local std::string err;
void req(bool b,const char*s){if(!b)throw std::runtime_error(s);}
uint32_t u32(const uint8_t*p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
float f32(const uint8_t*p){uint32_t v=u32(p);float f;std::memcpy(&f,&v,4);return f;}
struct Reader{const uint8_t*p;size_t len,pos=0;const uint8_t*read(size_t n){req(n<=len-pos,"NKV2 bounds");auto*a=p+pos;pos+=n;return a;}uint32_t num(){return u32(read(4));}};
struct Arr{std::vector<int> dims;std::vector<float> vals;int code=0;};
struct Model{std::map<std::string,Arr> a;std::vector<std::string> labels;void*head=nullptr;~Model(){if(head)neko_head_close(head);}};
std::unique_ptr<Model> load(const char*path,bool detector=false){
 std::ifstream f(path,std::ios::binary|std::ios::ate);req(bool(f),"visual open");auto sz=f.tellg();req(sz>=12&&sz<2'000'000,"visual size");std::vector<uint8_t>blob(size_t(sz),0);f.seekg(0);req(bool(f.read((char*)blob.data(),sz)),"visual read");
 const auto*p=blob.data();req(!std::memcmp(p,detector?"NKD2":"NKV2",4),"visual magic");uint32_t n=u32(p+4),cn=u32(p+8);req(n>0&&n<2'000'000&&cn==blob.size()-12,"NKV2 size");
 std::vector<uint8_t>raw(n);z_stream z{};z.next_in=blob.data()+12;z.avail_in=cn;z.next_out=raw.data();z.avail_out=n;req(inflateInit(&z)==Z_OK,"inflate init");int rc=inflate(&z,Z_FINISH);bool ok=rc==Z_STREAM_END&&z.total_in==cn&&z.total_out==n;inflateEnd(&z);req(ok,"NKV2 broken stream");
 Reader r{raw.data(),raw.size()};auto m=std::make_unique<Model>();uint32_t count=r.num(),labels=r.num();req(count==(detector?108u:111u)&&labels==(detector?0u:18710u),"tensor counts");
 for(uint32_t i=0;i<count;i++){
  auto*h=r.read(4);int k=h[0],code=h[1],nd=h[2];req(k>0&&code>=1&&code<=3&&nd<=4&&h[3]==0,"NKV2 tensor");
  std::string name((const char*)r.read(k),k);req(!m->a.count(name),"duplicate tensor");Arr a;a.code=code;size_t cnt=1;
  for(int j=0;j<nd;j++){auto d=r.num();req(d>0&&d<=250000&&cnt<=250000/d,"tensor dims");a.dims.push_back(d);cnt*=d;}
  const uint8_t*q=r.read(cnt*(code==1?1:code==2?4:8));
  if(code!=3){a.vals.resize(cnt);for(size_t j=0;j<cnt;j++){float v=code==1?float(int8_t(q[j])):f32(q+4*j);req(std::isfinite(v),"invalid tensor");a.vals[j]=v;}}
  m->a.emplace(name,std::move(a));
 }
 for(uint32_t i=0;i<labels;i++){const auto*q=r.read(2);int k=q[0]+256*q[1];m->labels.emplace_back((const char*)r.read(k),k);}
 req(r.pos==r.len,"NKV2 trailing");std::vector<std::string> names;
 for(const auto&kv:m->a)if(kv.first.size()>2&&kv.first.substr(kv.first.size()-2)==".q")names.push_back(kv.first.substr(0,kv.first.size()-2));
 for(const auto&k:names){
  auto qi=m->a.find(k+".q"),si=m->a.find(k+".scale");req(si!=m->a.end()&&!qi->second.dims.empty(),"scale missing");Arr a=qi->second;const auto&s=si->second.vals;req(s.size()==size_t(a.dims[0])&&a.vals.size()%s.size()==0,"scale shape");
  size_t group=a.vals.size()/s.size();for(size_t i=0;i<a.vals.size();i++){req(s[i/group]>0,"invalid scale");a.vals[i]*=s[i/group];}
  req(m->a.emplace(k,std::move(a)).second,"tensor overlap");m->a.erase(qi);m->a.erase(si);
 }
 // Raw parameters retain all original FP32 bits.
 names.clear();for(const auto&kv:m->a)if(kv.first.size()>4&&kv.first.substr(kv.first.size()-4)==".raw")names.push_back(kv.first.substr(0,kv.first.size()-4));
 for(const auto&k:names){auto it=m->a.find(k+".raw");req(m->a.emplace(k,std::move(it->second)).second,"raw tensor overlap");m->a.erase(it);}
 return m;
}
const Arr& get(const Model&m,const std::string&k){auto it=m.a.find(k);req(it!=m.a.end(),"parameter missing");return it->second;}
const std::vector<float>& val(const Model&m,const std::string&k,size_t n){const auto&a=get(m,k);req(a.vals.size()==n,"parameter size");return a.vals;}
struct Img{int c,h,w;std::vector<float> v;Img(int C,int H,int W):c(C),h(H),w(W),v(size_t(C)*H*W){}float&at(int ch,int y,int x){return v[(size_t(ch)*h+y)*w+x];}float at(int ch,int y,int x)const{return v[(size_t(ch)*h+y)*w+x];}};
Img conv(const Img&x,const Model&m,const std::string&k,int sy,int sx,bool dw){
 const auto&a=get(m,k+".0.weight");req(a.dims.size()==4,"conv weight");int o=a.dims[0],ic=a.dims[1],kh=a.dims[2],kw=a.dims[3];req(o>0&&o<=240&&kh<=7&&kw<=7&&kh%2&&kw%2&&((dw&&o==x.c&&ic==1)||(!dw&&ic==x.c)),"conv shape");
 Img y(o,(x.h+sy-1)/sy,(x.w+sx-1)/sx);const auto&w=a.vals;
 const auto&bm=val(m,k+".1.running_mean",o);const auto&bv=val(m,k+".1.running_var",o);const auto&bw=val(m,k+".1.weight",o);const auto&bb=val(m,k+".1.bias",o);
 for(int co=0;co<o;co++){
  const float gain=bw[co]/std::sqrt(bv[co]+1e-5f);
  for(int yy=0;yy<y.h;yy++)for(int xx=0;xx<y.w;xx++){
   float acc=0;for(int ci=0;ci<ic;ci++)for(int ky=0;ky<kh;ky++){int iy=yy*sy+ky-kh/2;if(iy<0||iy>=x.h)continue;
    for(int kx=0;kx<kw;kx++){int ix=xx*sx+kx-kw/2;if(ix>=0&&ix<x.w)acc+=x.at(dw?co:ci,iy,ix)*w[((co*ic+ci)*kh+ky)*kw+kx];}}
   y.at(co,yy,xx)=std::max(0.f,(acc-bm[co])*gain+bb[co]);
  }
 }
 return y;
}
using Vec=std::vector<float>;
float gelu(float v){return .5f*v*(1.f+std::erf(v*.7071067811865475f));}
float sig(float v){return 1.f/(1.f+std::exp(-v));}
Vec linear(const Vec&x,int t,int in,int out,const Model&m,const std::string&k){
 req(x.size()==size_t(t)*in,"linear input");const auto&w=val(m,k+".weight",size_t(in)*out),&b=val(m,k+".bias",out);Vec y(size_t(t)*out);
 for(int i=0;i<t;i++)for(int j=0;j<out;j++){float a=0;for(int k=0;k<in;k++)a+=x[size_t(i)*in+k]*w[size_t(j)*in+k];y[size_t(i)*out+j]=a+b[j];}
 return y;
}
Vec depth1(const Vec&x,int t,const Model&m,const std::string&k,int dil){
 const auto&w=val(m,k+".weight",96*5),&b=val(m,k+".bias",96);Vec y(x.size());
 for(int i=0;i<t;i++)for(int j=0;j<96;j++){float a=0;for(int z=0;z<5;z++){int p=i+(z-2)*dil;if(p>=0&&p<t)a+=x[size_t(p)*96+j]*w[j*5+z];}y[size_t(i)*96+j]=a+b[j];}
 return y;
}
Vec gru(const Vec&x,int t,const Model&m,bool reverse){
 const std::string s=reverse?"_reverse":"";const auto&wi=val(m,"gru.weight_ih_l0"+s,180*96),&wh=val(m,"gru.weight_hh_l0"+s,180*60),&bi=val(m,"gru.bias_ih_l0"+s,180),&bh=val(m,"gru.bias_hh_l0"+s,180);
 Vec y(size_t(t)*60);float h[60]={},a[180],b[180];
 for(int it=0;it<t;it++){int i=reverse?t-1-it:it;
  for(int j=0;j<180;j++){float xx=0,hh=0;for(int k=0;k<96;k++)xx+=x[size_t(i)*96+k]*wi[j*96+k];for(int k=0;k<60;k++)hh+=h[k]*wh[j*60+k];a[j]=xx+bi[j];b[j]=hh+bh[j];}
  for(int j=0;j<60;j++){float r=sig(a[j]+b[j]),u=sig(a[60+j]+b[60+j]),n=std::tanh(a[120+j]+r*b[120+j]);h[j]=(1-u)*n+u*h[j];y[size_t(i)*60+j]=h[j];}
 }return y;
}
Vec features(const Model&m,const float*input,int width){
 req(input&&width>=8&&width<=MAX_W&&width%8==0,"input width");Img x(3,48,width);
 for(size_t i=0;i<x.v.size();i++){req(std::isfinite(input[i])&&std::abs(input[i])<=2,"input invalid");x.v[i]=input[i];}
 x=conv(x,m,"body.0",2,2,false);
 const int sy[5]={2,2,2,1,1},sx[5]={2,2,1,1,1};
 for(int j=1;j<=5;j++){auto name="body."+std::to_string(j);x=conv(x,m,name+".0",sy[j-1],sx[j-1],true);x=conv(x,m,name+".1",1,1,false);}
 req(x.h==3&&x.c==80,"visual shape");int t=x.w;Vec v(size_t(t)*240);
 for(int i=0;i<t;i++)for(int c=0;c<80;c++)for(int y=0;y<3;y++)v[size_t(i)*240+c*3+y]=x.at(c,y,i);
 auto z=linear(v,t,240,96,m,"project.0");const auto&lw=val(m,"project.1.weight",96),&lb=val(m,"project.1.bias",96);
 for(int i=0;i<t;i++){float*row=z.data()+size_t(i)*96;float mean=0,var=0;for(int j=0;j<96;j++)mean+=row[j];mean/=96;for(int j=0;j<96;j++){float d=row[j]-mean;var+=d*d;}float inv=1/std::sqrt(var/96+1e-5f);for(int j=0;j<96;j++)row[j]=gelu((row[j]-mean)*inv*lw[j]+lb[j]);}
 auto c=depth1(z,t,m,"context.0",1);c=linear(c,t,96,96,m,"context.1");for(float&v:c)v=gelu(v);c=depth1(c,t,m,"context.3",2);c=linear(c,t,96,96,m,"context.4");for(size_t i=0;i<z.size();i++)z[i]+=c[i];
 auto a=gru(z,t,m,false),b=gru(z,t,m,true),out=linear(z,t,96,120,m,"skip");const auto&mean=val(m,"mean",D),&std=val(m,"std",D);
 for(int i=0;i<t;i++)for(int j=0;j<D;j++){auto n=size_t(i)*D+j;out[n]=(out[n]+(j<60?a[size_t(i)*60+j]:b[size_t(i)*60+j-60]))*std[j]+mean[j];}
 return out;
}
Img resize_bilinear(const Img&x,int h,int w){
 Img out(x.c,h,w);
 for(int y=0;y<h;y++){float fy=std::max(0.f,(y+.5f)*x.h/h-.5f);int y0=std::min(x.h-1,int(fy)),y1=std::min(x.h-1,y0+1);float ay=fy-y0;
  for(int x0=0;x0<w;x0++){float fx=std::max(0.f,(x0+.5f)*x.w/w-.5f);int x1=std::min(x.w-1,int(fx)),x2=std::min(x.w-1,x1+1);float ax=fx-x1;
   for(int c=0;c<x.c;c++){float a=x.at(c,y0,x1)*(1-ax)+x.at(c,y0,x2)*ax,b=x.at(c,y1,x1)*(1-ax)+x.at(c,y1,x2)*ax;out.at(c,y,x0)=a*(1-ay)+b*ay;}
  }
 }return out;
}
Img detector(const Model&m,const float*input,int h,int w){
 req(input&&h>0&&h<=2048&&w>0&&w<=2048&&size_t(h)*w<=1024*1024,"detector input dims");Img x(3,h,w);
 for(size_t i=0;i<x.v.size();i++){req(std::isfinite(input[i])&&std::abs(input[i])<=6,"detector input invalid");x.v[i]=input[i];}
 auto a=conv(x,m,"stem",2,2,false);auto b=a;
 for(int j=0;j<5;j++){auto n="body."+std::to_string(j);b=conv(b,m,n+".0",j==0?2:1,j==0?2:1,true);b=conv(b,m,n+".1",1,1,false);}
 b=resize_bilinear(b,a.h,a.w);Img c(a.c+b.c,a.h,a.w);std::copy(a.v.begin(),a.v.end(),c.v.begin());std::copy(b.v.begin(),b.v.end(),c.v.begin()+a.v.size());
 for(int j=0;j<2;j++){auto n="fuse."+std::to_string(j);c=conv(c,m,n+".0",1,1,true);c=conv(c,m,n+".1",1,1,false);}
 const auto&wt=val(m,"out.weight",c.c),&bias=val(m,"out.bias",1);Img small(1,c.h,c.w);
 for(int i=0;i<c.h;i++)for(int j=0;j<c.w;j++){float t=0;for(int k=0;k<c.c;k++)t+=c.at(k,i,j)*wt[k];small.at(0,i,j)=t+bias[0];}
 auto out=resize_bilinear(small,h,w);for(auto &z:out.v)z=sig(z);return out;
}

}
extern "C" {
const char* neko_v3_error(){return v3::err.c_str();}
void* neko_v3_open_detector(const char*path){try{return v3::load(path,true).release();}catch(const std::exception&e){v3::err=e.what();return nullptr;}}
int neko_v3_detect(void*p,const float*x,int h,int w,float*out,int capacity){try{v3::req(p&&out&&h>0&&w>0&&h<=2048&&w<=2048&&capacity>=h*w,"detector output");auto m=v3::detector(*static_cast<v3::Model*>(p),x,h,w);std::copy(m.v.begin(),m.v.end(),out);return h*w;}catch(const std::exception&e){v3::err=e.what();return -1;}}
void* neko_v3_open(const char*visual,const char*head){try{auto m=v3::load(visual);m->head=neko_head_open(head);v3::req(m->head,"head load");return m.release();}catch(const std::exception&e){v3::err=e.what();return nullptr;}}
void neko_v3_close(void*p){delete static_cast<v3::Model*>(p);}
int neko_v3_features(void*p,const float*x,int width,float*out,int capacity){try{v3::req(p&&out&&width>=8&&width<=v3::MAX_W&&width%8==0&&capacity>=width/8*120,"feature output");auto f=v3::features(*static_cast<v3::Model*>(p),x,width);std::copy(f.begin(),f.end(),out);return width/8;}catch(const std::exception&e){v3::err=e.what();return -1;}}
int neko_v3_top1(void*p,const float*x,int width,int*out,int capacity,int workers){try{v3::req(p&&out&&width>=8&&width<=v3::MAX_W&&width%8==0&&capacity>=width/8,"top1 output");auto&m=*static_cast<v3::Model*>(p);auto f=v3::features(m,x,width);return neko_head_top1_parallel(m.head,f.data(),width/8,out,workers);}catch(const std::exception&e){v3::err=e.what();return -1;}}
const char* neko_v3_label(void*p,int id){if(!p||id<0||id>=18710)return nullptr;return static_cast<v3::Model*>(p)->labels[id].c_str();}
}
