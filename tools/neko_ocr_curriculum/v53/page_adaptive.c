// V53 page-only adaptive padding; preserve V52 for CJK and long lines.
// No semantic rewriting, no reference text, no confidence claim.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stddef.h>
#include <math.h>
extern int neko_v53_scored(void*,const uint8_t*,size_t,int,int,size_t,int*,int,int,double*);
extern int neko_v50_recognize_rgb(void*,const uint8_t*,size_t,int,int,size_t,int*,int,int,int*);
extern const char*neko_v47_label(void*,int);
static int max(int a,int b){return a>b?a:b;}static int min(int a,int b){return a<b?a:b;}
static int gray(const uint8_t*p){return (19595*p[0]+38470*p[1]+7471*p[2]+32768)>>16;}
static int round_even(int n,int d){int q=n/d,r=n%d;return q+(2*r>d||(2*r==d&&(q&1)));}
static int japanese(void*m,const int*a,int n){
 for(int i=0;i<n;i++){
  const unsigned char*s=(const unsigned char*)neko_v47_label(m,a[i]);if(!s)return 1;
  unsigned u=0;if(s[0]>=0xe0&&s[0]<0xf0&&s[1]&&s[2])u=((s[0]&15)<<12)|((s[1]&63)<<6)|(s[2]&63);
  else if(s[0]>=0xf0&&s[0]<0xf5&&s[1]&&s[2]&&s[3])u=((s[0]&7)<<18)|((s[1]&63)<<12)|((s[2]&63)<<6)|(s[3]&63);
  if((u>=0x3040&&u<=0x30ff)||(u>=0x31f0&&u<=0x31ff)||(u>=0x3400&&u<=0x9fff)||(u>=0xf900&&u<=0xfaff)||(u>=0xff66&&u<=0xff9f)||(u>=0x20000&&u<=0x323af)||u==0x3005)return 1;
 }return 0;
}
static double evidence(const double*s){return (.25*s[1]+.75*s[2])/s[5];}
int neko_v53_page_rgb(void*m,const uint8_t*r,size_t bytes,int w,int h,size_t st,int*out,int cap,int workers,int*route){
 if(!m||!r||!out||!route||w<1||h<1||w>32768||h>32768||st<(size_t)w*3||st>SIZE_MAX/(size_t)h||bytes<(size_t)(h-1)*st+(size_t)w*3||cap<512||workers<1||workers>4)return -1;
 *route=0;
 if(w>=600)return neko_v50_recognize_rgb(m,r,bytes,w,h,st,out,cap,workers,route);
 double a[6],b[6];int n=neko_v53_scored(m,r,bytes,w,h,st,out,cap,workers,a);
 if(n<=0||japanese(m,out,n)||a[5]<=0)return n;
 int hist[256]={0},l=w,t=h,rr=0,bb=0;
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){int g=gray(r+(size_t)y*st+x*3);hist[g]++;if(g<205){l=min(l,x);t=min(t,y);rr=max(rr,x+1);bb=max(bb,y+1);}}
 if(rr<=l||bb<=t)return n;
 int gh=bb-t,q=max(1,round_even(gh*22,100)),u=max(2,round_even(gh*25,100)),d=max(2,round_even(gh*55,100));
 int nw=rr-l+2*q,nh=gh+u+d;size_t stride=(size_t)nw*3,size=stride*nh;
 if(nw>32768||nh>32768||size>64u*1024*1024)return n;
 int count=0,bg=0,target=(int)(((int64_t)w*h-1)*85/100);
 for(;bg<255;bg++){count+=hist[bg];if(count>target)break;}bg=max(220,bg);
 uint8_t*z=malloc(size);if(!z)return n;memset(z,bg,size);
 int ll=q<2?l:max(0,l-2),right=q<2?rr:min(w,rr+2),tt=max(0,t-2),bottom=min(h,bb+2);
 for(int y=tt;y<bottom;y++)memcpy(z+(size_t)(u+y-t)*stride+(q+ll-l)*3,r+(size_t)y*st+ll*3,(size_t)(right-ll)*3);
 int alt[512],k=neko_v53_scored(m,z,size,nw,nh,stride,alt,512,workers,b);free(z);
 if(k>0&&!japanese(m,alt,k)&&b[5]>0&&evidence(b)>evidence(a)+.1){memcpy(out,alt,(size_t)k*sizeof(int));*route=2;return k;}
 return n;
}
