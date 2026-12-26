// V47 tiny visual glyph bank; separate from the V46 sequence engine.
// No language-model inference. Only image-derived square-glyph features.
// Bank entries are supervised regular-font prototypes; 12x12 two-bit density.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <zlib.h>
enum {G=12,N=144,PACKED=36,MAX_CLASSES=768,MAX_GLYPHS=12,MAX_WIDTH=4096,RECORD=2+2*(1+PACKED)};
typedef struct {int n;uint8_t*records;uint8_t old[(MAX_CLASSES+7)/8];} GlyphBank;
static int original(const GlyphBank*b,int i){return (b->old[i>>3]>>(i&7))&1;}
static uint32_t rd32(const uint8_t*p){return (uint32_t)p[0]|(uint32_t)p[1]<<8|(uint32_t)p[2]<<16|(uint32_t)p[3]<<24;}
static int id_at(const uint8_t*p){return p[0]|p[1]<<8;}
void*neko_glyph_open(const char*path){
 if(!path)return NULL;FILE*f=fopen(path,"rb");if(!f)return NULL;
 if(fseek(f,0,SEEK_END)){fclose(f);return NULL;}long n=ftell(f);
 if(n<16||n>100000||fseek(f,0,SEEK_SET)){fclose(f);return NULL;}
 uint8_t*p=malloc((size_t)n);if(!p){fclose(f);return NULL;}
 size_t got=fread(p,1,(size_t)n,f);fclose(f);if(got!=(size_t)n){free(p);return NULL;}
 int v3=!memcmp(p,"NKG3",4),v2=v3||!memcmp(p,"NKG2",4),header=v2?16:12;
 if((!v2&&memcmp(p,"NKG1",4))||(v2&&rd32(p+12)!=0)){free(p);return NULL;}
 unsigned count=rd32(p+4),raw=rd32(p+8);if(count<1||count>MAX_CLASSES||raw!=count*RECORD){free(p);return NULL;}
 GlyphBank*b=calloc(1,sizeof(*b));if(!b){free(p);return NULL;}
 if(v3){unsigned mask=(count+7)/8;if((unsigned)n<=16+mask){free(p);free(b);return NULL;}memcpy(b->old,p+16,mask);header+=mask;int nold=0;for(unsigned i=0;i<count;i++)nold+=original(b,(int)i);if(nold!=480){free(p);free(b);return NULL;}}
 else memset(b->old,255,sizeof(b->old));
 b->records=malloc(raw);uint8_t*q=v2?malloc(raw):b->records;
 if(!b->records||!q){if(v2)free(q);free(b->records);free(b);free(p);return NULL;}
 z_stream z={0};z.next_in=p+header;z.avail_in=(uInt)n-header;z.next_out=q;z.avail_out=raw;
 if(inflateInit(&z)!=Z_OK){if(v2)free(q);free(b->records);free(b);free(p);return NULL;}
 int rc=inflate(&z,Z_FINISH),ok=rc==Z_STREAM_END&&z.total_in==(uLong)n-header&&z.total_out==raw;inflateEnd(&z);free(p);
 if(v2){
  if(ok){unsigned id=0;
   for(unsigned i=0;i<count;i++){
    unsigned delta=q[i]|(unsigned)q[count+i]<<8;id+=delta;
    if(!delta||id>=18710){ok=0;break;}
    uint8_t*d=b->records+i*RECORD;d[0]=(uint8_t)id;d[1]=(uint8_t)(id>>8);
    d[2]=q[2*count+i];d[39]=q[3*count+i];
    memcpy(d+3,q+4*count+i*PACKED,PACKED);memcpy(d+40,q+40*count+i*PACKED,PACKED);
   }
  }free(q);
 }
 if(ok)for(unsigned i=0;i<count;i++){int id=id_at(b->records+i*RECORD);if(id<=0||id>=18710||(i&&id<=id_at(b->records+(i-1)*RECORD))){ok=0;break;}}
 if(!ok){free(b->records);free(b);return NULL;}b->n=(int)count;return b;
}
void neko_glyph_close(void*p){GlyphBank*b=p;if(b){free(b->records);free(b);}}
static int ink(const float*x,int w,int y,int i){
 size_t k=(size_t)y*w+i;float v=(x[k]+x[(size_t)48*w+k]+x[(size_t)96*w+k])*(1.0f/3.0f);
 return v<.2f;
}
static int bounds(const float*x,int w,int left,int right,int*minx,int*maxx,int*miny,int*maxy){
 *minx=right;*maxx=left-1;*miny=48;*maxy=-1;int amount=0;
 for(int y=0;y<48;y++)for(int i=left;i<right;i++)if(ink(x,w,y,i)){if(i<*minx)*minx=i;if(i>*maxx)*maxx=i;if(y<*miny)*miny=y;if(y>*maxy)*maxy=y;amount++;}
 return amount;
}
// integer-area averaging of tight glyph bounding box into the common grid.
// Pixel contribution uses exact integer overlap, independent of CPU rounding.
static int describe(const float*x,int w,int left,int right,uint8_t*out){
 int l,r,t,b;int amount=bounds(x,w,left,right,&l,&r,&t,&b),gw=r-l+1,gh=b-t+1;
 if(amount<15||gw<6||gh<9||gw>2*gh||gh>2*gw)return 0;
 out[0]=(uint8_t)((gw*32+gh/2)/gh); // aspect, 32 is square
 for(int gy=0;gy<G;gy++)for(int gx=0;gx<G;gx++){
  int top=gy*gh,bot=(gy+1)*gh,lo=gx*gw,hi=(gx+1)*gw,sum=0;
  for(int y=top/G;y<(bot+G-1)/G;y++){
   int yp=(y+1)*G<bot?(y+1)*G:bot;int ym=y*G>top?y*G:top;
   for(int i=lo/G;i<(hi+G-1)/G;i++){
    int xp=(i+1)*G<hi?(i+1)*G:hi;int xm=i*G>lo?i*G:lo;
    if(ink(x,w,t+y,l+i))sum+=(yp-ym)*(xp-xm);
   }
  }
  out[1+gy*G+gx]=(uint8_t)((3*sum+gw*gh/2)/(gw*gh));
 }
 return 1;
}
// Conservative geometry: square-glyph line, no forced segmentation on
// non-square layout. The predicted character count is input, not reference.
int neko_glyph_describe(const float*x,int w,int active,int n,uint8_t*out,int capacity){
 if(!x||!out||w<8||w>MAX_WIDTH||active<1||active>w||n<1||n>MAX_GLYPHS||capacity<n*(N+1))return -1;
 int l,r,t,b;if(bounds(x,w,0,active,&l,&r,&t,&b)<20)return 0;
 int span=r-l+1,h=b-t+1;
 if(n==1)return describe(x,w,l,r+1,out)?1:0;
 if(h<12||span*10<n*h*6||span*10>n*h*17)return 0;
 int col[MAX_WIDTH]={0};for(int i=l;i<=r;i++)for(int y=t;y<=b;y++)col[i]+=ink(x,w,y,i);
 int cuts[MAX_GLYPHS+1],pitch=(span+n/2)/n,radius=pitch/5;cuts[0]=l;cuts[n]=r+1;
 for(int k=1;k<n;k++){
  int expect=l+(k*span+n/2)/n,lo=expect-radius,hi=expect+radius,best=expect,score=INT32_MAX;
  if(lo<cuts[k-1]+pitch/2)lo=cuts[k-1]+pitch/2;if(hi>r-1)hi=r-1;
  for(int i=lo;i<=hi;i++){int s=4*(col[i-1]+col[i])+abs(i-expect);if(s<score){best=i;score=s;}}
  if(score==INT32_MAX||col[best-1]+col[best]>h)return 0;cuts[k]=best;
 }
 for(int i=0;i<n;i++)if(!describe(x,w,cuts[i],cuts[i+1],out+i*(N+1)))return 0;
 return n;
}
static int distance(const uint8_t*q,const uint8_t*p,int limit){
 int v=2*abs((int)q[0]-p[0]);
 for(int i=0;i<N;i+=4){unsigned z=p[1+i/4];v+=abs((int)q[i+1]-(int)(z&3))+abs((int)q[i+2]-(int)((z>>2)&3))+abs((int)q[i+3]-(int)((z>>4)&3))+abs((int)q[i+4]-(int)(z>>6));if(v>limit)return v;}return v;
}
// Each glyph returns base, nearest and runner-up distances. Reference-free.
// The caller can choose calibrated margins; if current ID is absent, do not
// silently replace it. Output arrays are separate from the base OCR result.
int neko_glyph_query(void*ptr,const float*x,int w,int active,const int*ids,int n,int*out,int*metrics){
 GlyphBank*b=ptr;if(!b||!ids||!out||!metrics||n<1||n>MAX_GLYPHS)return -1;
 uint8_t q[MAX_GLYPHS*(N+1)];if(neko_glyph_describe(x,w,active,n,q,sizeof(q))!=n)return 0;
 for(int i=0;i<n;i++){
  int old=INT32_MAX,best=INT32_MAX,second=INT32_MAX,alt=ids[i];const uint8_t*src=q+i*(N+1);
  for(int j=0;j<b->n;j++){const uint8_t*p=b->records+j*RECORD;int id=id_at(p),limit=id==ids[i]?INT32_MAX:second,a=distance(src,p+2,limit),c=distance(src,p+2+1+PACKED,limit),s=a<c?a:c;
   if(id==ids[i])old=s;if(s<best){second=best;best=s;alt=id;}else if(s<second)second=s;
  }
  out[i]=alt;metrics[3*i]=old;metrics[3*i+1]=best;metrics[3*i+2]=second;
 }
 return n;
}
// Local bounds inferred only from aligned neighboring characters.
// Refine via nearby low-ink cuts; reject implausible isolated glyph geometry.
int neko_glyph_local(void*ptr,const float*x,int w,int active,int left,int right,int id,int*out,int*metrics){
 GlyphBank*b=ptr;if(!b||!x||!out||!metrics||w<8||w>MAX_WIDTH||active<1||active>w)return 0;
 if(left<0)left=0;if(right>active)right=active;if(right-left<8||right-left>70)return 0;
 // Snap midpoint near an intercharacter valley; narrow crops are rejected.
 int start=left,end=right;
 for(int side=0;side<2;side++){
  int v=side?right:left;if(v==0||v==active)continue;
  int best=INT32_MAX,z=v;for(int i=v-4;i<=v+4;i++)if(i>0&&i<active){
   int a=0;for(int y=0;y<48;y++)a+=ink(x,w,y,i)+ink(x,w,y,i-1);
   int score=4*a+abs(i-v);if(score<best){z=i;best=score;}
  }if(side)end=z;else start=z;
 }
 if(end-start<8)return 0;
 int l,r,t,bot;int amount=bounds(x,w,start,end,&l,&r,&t,&bot),gw=r-l+1,gh=bot-t+1;
 if(amount<20||gh<12||gw*10<gh*6||gw*10>gh*15)return 0;
 uint8_t q[N+1];if(!describe(x,w,start,end,q))return 0;
 int old=INT32_MAX,best=INT32_MAX,second=INT32_MAX,alt=id;
 for(int j=0;j<b->n;j++){
  if(!original(b,j))continue;const uint8_t*p=b->records+j*RECORD;int k=id_at(p),limit=k==id?INT32_MAX:second,a=distance(q,p+2,limit),c=distance(q,p+2+1+PACKED,limit),s=a<c?a:c;
  if(k==id)old=s;if(s<best){second=best;best=s;alt=k;}else if(s<second)second=s;
 }
 *out=alt;metrics[0]=old;metrics[1]=best;metrics[2]=second;return 1;
}
int neko_glyph_has(void*ptr,int id){
 GlyphBank*b=ptr;if(!b)return 0;int lo=0,hi=b->n;
 while(lo<hi){int mid=lo+(hi-lo)/2,k=id_at(b->records+mid*RECORD);if(k<id)lo=mid+1;else hi=mid;}
 return lo<b->n&&id_at(b->records+lo*RECORD)==id&&original(b,lo);
}
