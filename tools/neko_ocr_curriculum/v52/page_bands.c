// Conservative horizontal text-line region proposals; no recognition or writes.
// Coordinates are half-open, in the analysis raster. Non-horizontal/complex
// layouts remain for manual cropping. Single-line input remains uncropped.
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
enum { MAX_DIM=2048, MAX_LINES=128 };
typedef struct {int a,b;} Span;
static int max(int a,int b){return a>b?a:b;}
static int min(int a,int b){return a<b?a:b;}
static int threshold(const uint8_t*p,int w,int h){
 int hist[256]={0},n=w*h;for(int i=0;i<n;i++)hist[p[i]]++;
 int count=0,bg=255;for(;bg>0;bg--){count+=hist[bg];if(count>=n/8+1)break;}
 if(bg<100)return -1;
 return min(205,bg-36);
}
static int spans(const uint8_t*p,int w,int h,int left,int right,int t,Span*s,int cap){
 int m=0,start=-1,last=-1,need=max(2,(right-left)/500),gap=max(1,h/600);
 for(int y=0;y<h;y++){
  int count=0;for(int x=left;x<right;x++)count+=p[(size_t)y*w+x]<t;
  if(count>=need){if(start<0)start=y;last=y;}
  else if(start>=0&&y-last>gap){if(m>=cap)return -2;s[m++]=(Span){start,last+1};start=last=-1;}
 }
 if(start>=0){if(m>=cap)return -2;s[m++]=(Span){start,last+1};}
 // Small component fragments near a text band (e.g. dots or accents)
 // may join the closer band rather than produce an independent OCR line.
 int tallest=0;for(int i=0;i<m;i++)tallest=max(tallest,s[i].b-s[i].a);
 int typical=0,hh[MAX_LINES],k=0;for(int i=0;i<m;i++){int q=s[i].b-s[i].a;if(q>=max(3,tallest/5))hh[k++]=q;}
 for(int i=1;i<k;i++){int z=hh[i],j=i;while(j&&hh[j-1]>z){hh[j]=hh[j-1];j--;}hh[j]=z;}
 typical=k?hh[k/2]:tallest;
 for(int i=0;i<m&&m>1;){
  int height=s[i].b-s[i].a;if(height>=max(3,typical/3)){i++;continue;}
  int prev=i?s[i].a-s[i-1].b:MAX_DIM,next=i+1<m?s[i+1].a-s[i].b:MAX_DIM;
  if(min(prev,next)>max(2,typical/3)){i++;continue;}
  if(prev<=next){s[i-1].b=s[i].b;memmove(s+i,s+i+1,(size_t)(--m-i)*sizeof(*s));i=max(0,i-1);}
  else{s[i+1].a=s[i].a;memmove(s+i,s+i+1,(size_t)(--m-i)*sizeof(*s));}
 }
 return m;
}
static int regions(const uint8_t*p,int w,int h,int left,int right,int t,int*out,int cap,int allow_full){
 Span s[MAX_LINES];int n=spans(p,w,h,left,right,t,s,MAX_LINES);if(n<=0)return n;if(n>cap)return -2;
 if(n==1&&allow_full){
  int l=right,r=left-1;for(int y=s[0].a;y<s[0].b;y++)for(int x=left;x<right;x++)if(p[(size_t)y*w+x]<t){l=min(l,x);r=max(r,x);}
  if(r<l||s[0].b-s[0].a>2*(r-l+1))return -2;
  out[0]=left;out[1]=0;out[2]=right;out[3]=h;return 1;
 }
 for(int i=0;i<n;i++){
  int a=s[i].a,b=s[i].b,l=right,r=left-1;int line_h=b-a;
  for(int y=a;y<b;y++)for(int x=left;x<right;x++)if(p[(size_t)y*w+x]<t){l=min(l,x);r=max(r,x);}
  if(r<l||line_h>2*(r-l+1)||line_h>h/2)return -2;
  // Padding maintains ascenders/descenders and does not cross another band.
  int py=max(2,line_h/3),px=max(3,line_h/2);
  int top=i?(s[i-1].b+a)/2:0,bot=i+1<n?(b+s[i+1].a)/2:h;
  out[4*i]=max(left,l-px);out[4*i+1]=max(top,a-py);out[4*i+2]=min(right,r+1+px);out[4*i+3]=min(bot,b+py);
 }
 return n;
}
// Returns line count, 0=blank, -1=invalid, -2=complex/uncertain.
int neko_v52_bands(const uint8_t*p,size_t len,int w,int h,int*out,int cap){
 if(!p||!out||w<1||h<1||w>MAX_DIM||h>MAX_DIM||len<(size_t)w*h||cap<1||cap>MAX_LINES)return -1;
 int t=threshold(p,w,h);if(t<0)return -2;
 // Identify a sufficiently broad continuous vertical gutter, but only if
 // both sides contain at least two horizontal bands. Never split a single
 // equation/short line at whitespace. Choose the widest central gutter.
 int col[MAX_DIM]={0},start=-1,cut=-1,wide=0;
 for(int x=0;x<w;x++){
  for(int y=0;y<h;y++)col[x]+=p[(size_t)y*w+x]<t;
  if(!col[x]){if(start<0)start=x;}
  else if(start>=0){int span=x-start;if(start>=w/5&&x<=4*w/5&&span>=max(12,w/28)&&span>wide){wide=span;cut=(start+x)/2;}start=-1;}
 }
 if(cut>0){
  Span a[MAX_LINES],b[MAX_LINES];int n=spans(p,w,h,0,cut,t,a,MAX_LINES),m=spans(p,w,h,cut,w,t,b,MAX_LINES);
  if(n>=2&&m>=2){if(n+m>cap)return -2;int r=regions(p,w,h,0,cut,t,out,cap,0);if(r<1)return -2;int q=regions(p,w,h,cut,w,t,out+4*r,cap-r,0);if(q<1)return -2;return r+q;}
 }
 return regions(p,w,h,0,w,t,out,cap,1);
}
