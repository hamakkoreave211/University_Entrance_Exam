// V50 image-only long-line geometry normalization. No text-dependent
// correction and no vocabulary restrictions on the underlying model.
#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stddef.h>
#define WMAX 4096
#define HMODEL 48
#define NMAX (WMAX*3*HMODEL)
#define NBIN 16
extern int neko_v3_prepare_rgb(const uint8_t*,size_t,int,int,size_t,float*,size_t,int*);
extern int neko_v49_decode(void*,const float*,int,int,int*,int,int,int,double,double,double,double,int,int,int*);
extern const char*neko_v47_label(void*,int);
static int valid(const uint8_t*rgb,size_t bytes,int w,int h,size_t stride){
 return rgb&&w>0&&h>0&&w<=32768&&h<=32768&&stride>=(size_t)w*3&&stride<=SIZE_MAX/(size_t)h&&bytes>=(size_t)(h-1)*stride+(size_t)w*3;
}
static int dark(const uint8_t*p){return (int)p[0]+p[1]+p[2]<495;}
typedef struct {double slope,low,high,ratio;int w,h;} Deskew;
static int geometry(const uint8_t*rgb,size_t bytes,int w,int h,size_t stride,Deskew*g){
 if(!valid(rgb,bytes,w,h,stride)||w<600||h>1024||w<5*h)return 0;
 int xmin=w,xmax=-1,count=0;
 for(int y=0;y<h;y++)for(int x=0;x<w;x++)if(dark(rgb+(size_t)y*stride+3*x)){
  if(x<xmin)xmin=x;if(x>xmax)xmax=x;count++;
 }
 int width=xmax-xmin+1;if(count<50||width<220||width<5*h)return 0;
 int bins=width/(h/2>24?h/2:24);if(bins<3)bins=3;if(bins>NBIN)bins=NBIN;
 int nn[NBIN]={0};double xx[NBIN]={0},yy[NBIN]={0};
 for(int y=0;y<h;y++)for(int x=xmin;x<=xmax;x++)if(dark(rgb+(size_t)y*stride+3*x)){
  int i=(int)((int64_t)(x-xmin)*bins/width);nn[i]++;xx[i]+=x;yy[i]+=y;
 }
 double sx=0,sy=0,sxy=0,sxx=0;int n=0;
 for(int i=0;i<bins;i++)if(nn[i]>=12){double x=xx[i]/nn[i],y=yy[i]/nn[i];sx+=x;sy+=y;sxy+=x*y;sxx+=x*x;n++;}
 if(n<3||n*sxx-sx*sx<1)return 0;
 double slope=(n*sxy-sx*sy)/(n*sxx-sx*sx);
 if(!isfinite(slope)||fabs(slope)>.06||fabs(slope)<.005)return 0;
 // Fixed 1/4-pixel histogram of skew-corrected vertical positions.
 int pad=(int)ceil(fabs(slope)*w*.5)+2;int cap=(h+2*pad+4)*4;
 int*hist=calloc((size_t)cap,sizeof(int));if(!hist)return 0;
 for(int y=0;y<h;y++)for(int x=xmin;x<=xmax;x++)if(dark(rgb+(size_t)y*stride+3*x)){
  int z=(int)floor(4*(y-slope*(x-w*.5)+pad));if(z>=0&&z<cap)hist[z]++;
 }
 int lo=0,hi=cap-1,sum=0;for(;lo<cap;lo++){sum+=hist[lo];if(sum>count*.002)break;}
 sum=0;for(;hi>=0;hi--){sum+=hist[hi];if(sum>count*.002)break;}free(hist);
 double low=lo*.25-pad,high=(hi+1)*.25-pad,ih=high-low;
 if(ih<12||ih>h||h/ih<1.9||h/ih>7)return 0;
 *g=(Deskew){slope,low,high,h/ih,w,h};return 1;
}
static double cubic(double x){x=fabs(x);if(x<1)return ((1.5*x-2.5)*x)*x+1;if(x<2)return (((-.5*x+2.5)*x-4)*x)+2;return 0;}
static uint8_t pixel(const uint8_t*r,int h,size_t st,int x,int y,int c){return y>=0&&y<h?r[(size_t)y*st+3*x+c]:r[c];}
static int prepare_alt(const uint8_t*rgb,size_t bytes,int w,int h,size_t st,float*x,size_t capacity,int*active,Deskew*g){
 (void)bytes;
 double ih=g->high-g->low;int t=(int)floor(g->low-.25*ih),b=(int)ceil(g->high+.25*ih),nh=b-t;
 if(nh<16||nh>h||w>32768||(size_t)nh*w*3>64u*1024*1024)return 0;
 size_t stride=(size_t)w*3,size=stride*(size_t)nh;
 uint8_t*alt=malloc(size);if(!alt)return 0;
 for(int ix=0;ix<w;ix++){
  double y0=t+g->slope*(ix+.5-w*.5);int base=(int)floor(y0);double frac=y0-base,z[4];
  for(int k=0;k<4;k++)z[k]=cubic(frac+1-k);
  for(int y=0;y<nh;y++)for(int c=0;c<3;c++){
   double v=0;for(int k=0;k<4;k++)v+=z[k]*pixel(rgb,h,st,ix,base+y+k-1,c);
   alt[(size_t)y*stride+3*ix+c]=(uint8_t)(v<0?0:v>255?255:floor(v+.5));
  }
 }
 int n=neko_v3_prepare_rgb(alt,size,w,nh,stride,x,capacity,active);free(alt);return n>0?n:0;
}
// Audit hook returns image geometry and the alternative tensor for C parity.
int neko_v50_alt_rgb(const uint8_t*r,size_t bytes,int w,int h,size_t st,float*x,size_t cap,int*active,double*meta){
 Deskew g;if(!meta||!x||!active||!geometry(r,bytes,w,h,st,&g))return 0;
 meta[0]=g.slope;meta[1]=g.ratio;meta[2]=g.high-g.low;
 return prepare_alt(r,bytes,w,h,st,x,cap,active,&g);
}
static int ascii_count(void*m,const int*ids,int n){
 int k=0;for(int i=0;i<n;i++){const char*s=neko_v47_label(m,ids[i]);if(s&&s[0]>0&&s[0]<127&&!s[1])k++;}return k;
}
int neko_v50_recognize_rgb(void*m,const uint8_t*r,size_t bytes,int w,int h,size_t st,int*out,int cap,int workers,int*route){
 if(!route||!m||!out||cap<512||workers<1||workers>4||!valid(r,bytes,w,h,st))return -1;
 *route=0;
 float*x=malloc((size_t)NMAX*sizeof(float));if(!x)return -1;
 int active=0,n=neko_v3_prepare_rgb(r,bytes,w,h,st,x,NMAX,&active),early=0;
 if(n<=0){free(x);return -1;}
 int count=neko_v49_decode(m,x,n,active,out,cap,workers,1,INFINITY,.25,.5,0.,0,1,&early);
 if(count<20||early||ascii_count(m,out,count)*20<count*19){free(x);return count;}
 Deskew d;if(!geometry(r,bytes,w,h,st,&d)||d.ratio<2.1||fabs(d.slope)<.008){free(x);return count;}
 n=prepare_alt(r,bytes,w,h,st,x,NMAX,&active,&d);if(n<=0){free(x);return count;}
 int other[512];early=0;int k=neko_v49_decode(m,x,n,active,other,512,workers,1,INFINITY,.25,.5,0.,0,1,&early);free(x);
 if(!early&&k>=count+1&&k<=cap&&ascii_count(m,other,k)*20>=19*k){memcpy(out,other,(size_t)k*sizeof(int));*route=1;return k;}
 return count;
}
