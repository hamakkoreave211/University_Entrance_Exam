// V3.4 optional high-precision phase ensemble. Reuse the V3.3 single C
// engine, no second model or added weight bytes. Raw logits may be used
// for joint rescoring: per-view log-softmax constants cancel for candidates.
#include "native_ocr_v33.c"
enum {PHASE_COUNT=4,STATES=2*FRAME_MAX+1};
static float phase_logit(Model*m,const float*x,int id){
 return dot(x,m->q+(size_t)id*D)*m->scale[id]+m->bias[id];
}
static double seq_score(Model*m,const float*f,int n,const int*seq,int k){
 int states=2*k+1;int ids[STATES];double a[STATES],b[STATES];
 for(int j=0;j<states;j++){ids[j]=j%2?seq[j/2]:0;a[j]=-INFINITY;}
 a[0]=phase_logit(m,f,0);if(k)a[1]=phase_logit(m,f,ids[1]);
 for(int i=1;i<n;i++){
  const float*x=f+(size_t)i*D;float blank=phase_logit(m,x,0);
  for(int j=0;j<states;j++){
   double s=a[j];if(j)s=logplus(s,a[j-1]);
   if(j>1&&ids[j]&&ids[j]!=ids[j-2])s=logplus(s,a[j-2]);
   b[j]=s+(ids[j]?phase_logit(m,x,ids[j]):blank);
  }
  memcpy(a,b,(size_t)states*sizeof(double));
 }
 return k?logplus(a[states-1],a[states-2]):a[0];
}
int neko_v3_decode_phase_joint(void*p,const float*x,int width,int active,int*out,int cap,int workers){
 if(!p||!x||!out||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||workers<1||workers>8)return -1;
 // Do not cut image content when constructing phase views at maximum width.
 if(active>MAX_W-6)return neko_v3_decode_beam(p,x,width,out,cap,workers,8);
 Arena*a=arena();if(!a)return -1;if(setjmp(a->jump)){clear(a);return -1;}
 Model*m=p;float*f[PHASE_COUNT];int ns[PHASE_COUNT],pred[PHASE_COUNT][FRAME_MAX],len[PHASE_COUNT];
 for(int v=0;v<PHASE_COUNT;v++){
  int dx=v*2,w=width;if(active+dx>w)w=(active+dx+31)&~31;
  if(w>MAX_W||cap<w/8){clear(a);return -1;}
  const float*in=x;float*tmp=NULL;
  if(dx){
   tmp=mem(a,(size_t)3*48*w*sizeof(float));memset(tmp,0,(size_t)3*48*w*sizeof(float));
   for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*w;const float*s=x+(size_t)i*width;
    for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)active*sizeof(float));}
   in=tmp;
  }
  ns[v]=w/8;f[v]=features(a,m,in,w);release(a,tmp);
  Top*t=mem(a,(size_t)ns[v]*sizeof(Top));beam_parallel(m,f[v],ns[v],t,workers);
  len[v]=prefix_ctc(a,t,ns[v],8,pred[v]);release(a,t);
 }
 int best=0;double max=-INFINITY;
 for(int i=0;i<PHASE_COUNT;i++){
  int dup=0;for(int j=0;j<i;j++)if(len[j]==len[i]&&!memcmp(pred[i],pred[j],(size_t)len[i]*sizeof(int)))dup=1;
  if(dup)continue;
  double s=0;for(int v=0;v<PHASE_COUNT;v++)s+=seq_score(m,f[v],ns[v],pred[i],len[i]);
  if(s>max){max=s;best=i;}
 }
 // If every candidate has zero probability in at least one other view,
 // fall back to the unshifted result rather than emit an arbitrary string.
 memcpy(out,pred[best],(size_t)len[best]*sizeof(int));int n=len[best];clear(a);return n;
}
