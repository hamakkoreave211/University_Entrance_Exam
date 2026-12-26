// V47 optional geometric rare-glyph recovery, preserving the V46 default.
// Freeze policy on the development set before evaluating the holdout.
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
extern void*neko_v43_open(const char*,const char*);
extern void neko_v43_close(void*);
extern const char*neko_v43_label(void*,int);
extern int neko_v44_decode(void*,const float*,int,int,int*,int,int,int,double,double,double,double,int,int,int*);
extern void*neko_glyph_open(const char*);
extern void neko_glyph_close(void*);
extern int neko_glyph_query(void*,const float*,int,int,const int*,int,int*,int*);
typedef struct {void*engine,*bank;} V47;
static int cjk(const char*s){
 if(!s)return 0;const uint8_t*p=(const uint8_t*)s;uint32_t u;size_t len=strlen(s);
 if(len==3&&(p[0]&0xf0)==0xe0&&(p[1]&0xc0)==0x80&&(p[2]&0xc0)==0x80)u=((p[0]&15)<<12)|((p[1]&63)<<6)|(p[2]&63);
 else if(len==4&&(p[0]&0xf8)==0xf0&&(p[1]&0xc0)==0x80&&(p[2]&0xc0)==0x80&&(p[3]&0xc0)==0x80)u=((p[0]&7)<<18)|((p[1]&63)<<12)|((p[2]&63)<<6)|(p[3]&63);
 else return 0;
 return (u>=0x3400&&u<=0x9fff)||(u>=0x20000&&u<=0x323af)||(u>=0xf900&&u<=0xfaff);
}
void*neko_v47_open(const char*visual,const char*head,const char*glyph){
 V47*m=calloc(1,sizeof(*m));if(!m)return NULL;m->engine=neko_v43_open(visual,head);
 if(!m->engine){free(m);return NULL;}
 if(glyph){m->bank=neko_glyph_open(glyph);if(!m->bank){neko_v43_close(m->engine);free(m);return NULL;}}
 return m;
}
void neko_v47_close(void*p){V47*m=p;if(m){neko_glyph_close(m->bank);neko_v43_close(m->engine);free(m);}}
const char*neko_v47_label(void*p,int id){V47*m=p;return m?neko_v43_label(m->engine,id):NULL;}
// Deployed candidate corrects only a known-bank base glyph. No insertion,
// deletion, change to other scripts, or context-driven replacement.
int neko_v47_refine(void*engine,void*bank,const float*x,int width,int active,int*ids,int n){
 if(!engine||!bank||!x||!ids||n<2||n>12)return 0;
 for(int i=0;i<n;i++)if(!cjk(neko_v43_label(engine,ids[i])))return 0;
 int alt[12],meta[36];if(neko_glyph_query(bank,x,width,active,ids,n,alt,meta)!=n)return 0;
 int changed=0;
 for(int i=0;i<n;i++){
  int old=meta[3*i],best=meta[3*i+1],second=meta[3*i+2];
  if(old!=INT_MAX&&alt[i]!=ids[i]&&best<=115&&old-best>=8&&second-best>=2){ids[i]=alt[i];changed++;}
 }
 return changed;
}
int neko_v47_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 V47*m=p;if(!m)return -1;
 int n=neko_v44_decode(m->engine,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early);
 if(n>0&&m->bank)neko_v47_refine(m->engine,m->bank,x,width,active,out,n);
 return n;
}
extern int neko_v48_decode_engine(void*,void*,const float*,int,int,int*,int,int,int,double,double,double,double,int,int,int*);
int neko_v48_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 V47*m=p;if(!m)return -1;
 return neko_v48_decode_engine(m->engine,m->bank,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early);
}

extern int neko_v49_decode_engine(void*,void*,const float*,int,int,int*,int,int,int,double,double,double,double,int,int,int*);
int neko_v49_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 V47*m=p;if(!m)return -1;
 return neko_v49_decode_engine(m->engine,m->bank,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early);
}
