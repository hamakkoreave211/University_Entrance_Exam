// Exact candidate certification using an inexpensive integer query.
// Full original Q5 head; no class deletion and no substitute score enters CTC.
// The integer dot is a screening bound only. Winning scores use original dot().
#include "phase_native.c"
#include <float.h>
typedef struct{Model visual;float*l1scale;float*biasabs;} Cert;
void*neko_v41_open(const char*visual,const char*head){
 if(!visual||!head)return NULL;Arena*a=arena();if(!a)return NULL;if(setjmp(a->jump)){clear(a);return NULL;}
 Cert*m=mem(a,sizeof(Cert));memset(m,0,sizeof(Cert));m->visual.a=a;load_visual(a,&m->visual,visual,0);load_head(a,&m->visual,head);
 m->l1scale=mem(a,V*sizeof(float));m->biasabs=mem(a,V*sizeof(float));
 for(int i=0;i<V;i++){int q=0;for(int j=0;j<D;j++)q+=abs(m->visual.q[(size_t)i*D+j]);m->l1scale[i]=q*m->visual.scale[i];m->biasabs[i]=fabsf(m->visual.bias[i]);}
 return m;
}
void neko_v41_close(void*p){if(p)clear(((Cert*)p)->visual.a);}
const char*neko_v41_label(void*p,int id){return neko_v3_label(p?&((Cert*)p)->visual:NULL,id);}
static int idot(const int16_t*x,const int8_t*q){
 int j=0,s=0;
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
 int32x4_t a=vdupq_n_s32(0),b=a;
 for(;j+8<=D;j+=8){int16x8_t qq=vmovl_s8(vld1_s8(q+j)),xx=vld1q_s16(x+j);a=vaddq_s32(a,vmull_s16(vget_low_s16(qq),vget_low_s16(xx)));b=vaddq_s32(b,vmull_s16(vget_high_s16(qq),vget_high_s16(xx)));}
 int32_t buf[4];vst1q_s32(buf,vaddq_s32(a,b));s=buf[0]+buf[1]+buf[2]+buf[3];
#elif defined(__SSE2__)
 __m128i a=_mm_setzero_si128(),b=a;
 for(;j+16<=D;j+=16){__m128i qq=_mm_loadu_si128((const __m128i*)(q+j)),sg=_mm_cmpgt_epi8(_mm_setzero_si128(),qq);a=_mm_add_epi32(a,_mm_madd_epi16(_mm_unpacklo_epi8(qq,sg),_mm_loadu_si128((const __m128i*)(x+j))));b=_mm_add_epi32(b,_mm_madd_epi16(_mm_unpackhi_epi8(qq,sg),_mm_loadu_si128((const __m128i*)(x+j+8))));}
 int32_t buf[4];_mm_storeu_si128((__m128i*)buf,_mm_add_epi32(a,b));s=buf[0]+buf[1]+buf[2]+buf[3];
#endif
 for(;j<D;j++)s+=(int)x[j]*q[j];return s;
}
static void insert_top(Top*t,int id,float v){
 if(!id)t->blank=v;
 if(v<=t->v[TOP_K-1])return;
 int k=TOP_K-1;while(k>0&&v>t->v[k-1]){t->v[k]=t->v[k-1];t->id[k]=t->id[k-1];k--;}t->v[k]=v;t->id[k]=(uint16_t)id;
}
// For finite, bounded x: 16-bit x quantization is exact integer arithmetic.
// |q·x - q·(qx*s)| <= max_error*sum|q|. For original fp32 dot,
// gamma_(D+4) < 1.5e-5; use >6x safety margin. Include original and screening
// multiply/add rounding, scale rounding, and a fixed 1e-4 absolute allowance.
// Compare upper bound to already-exact score; on invalid magnitude fall back.
static int cert_top(Cert*m,const float*x,Top*t){
 float maxabs=0;for(int j=0;j<D;j++){if(!isfinite(x[j])||fabsf(x[j])>1e10f){TopWork w={&m->visual,x,t,0,1};beam_logits(&w);return V;}maxabs=fmaxf(maxabs,fabsf(x[j]));}
 if(maxabs<1e-10f){TopWork w={&m->visual,x,t,0,1};beam_logits(&w);return V;}
 float scale=maxabs/32760.f;int16_t qx[D];double maxerr=0;
 for(int j=0;j<D;j++){int v=(int)lrintf(x[j]/scale);if(v>32760)v=32760;if(v<-32760)v=-32760;qx[j]=(int16_t)v;double e=fabs((double)x[j]-(double)v*(double)scale);if(e>maxerr)maxerr=e;}
 float error=(float)(maxerr+1e-4*(double)maxabs);
 for(int k=0;k<TOP_K;k++){t->v[k]=-INFINITY;t->id[k]=0;}int evaluated=0;
 for(int id=0;id<V;id++){const int8_t*q=m->visual.q+(size_t)id*D;float s=m->visual.scale[id],b=m->visual.bias[id];
  // Bounds use generous guard terms so the screening sum may be rounded.
  float approx=(float)idot(qx,q)*scale*s+b;
  float upper=approx+error*m->l1scale[id]+1e-4f*(fabsf(approx)+m->biasabs[id]+1.f);
  if(id&&isfinite(upper)&&upper<t->v[TOP_K-1])continue;
  float exact=dot(x,q)*s+b;insert_top(t,id,exact);evaluated++;
 }
 float mx=t->v[0];t->blank-=mx;for(int k=0;k<TOP_K;k++)t->v[k]-=mx;
 return evaluated;
}
typedef struct{Cert*m;const float*x;int width,active,view,cap,ok,n,k;Arena*a;float*f;uint64_t evals,frames,errors;int ids[FRAME_MAX],verify;} CWork;
static void*cwork(void*ptr){
 CWork*w=ptr;Arena*a=arena();if(!a)return NULL;w->a=a;if(setjmp(a->jump))return NULL;
 int dx=w->view*2,n=w->width;if(w->active+dx>n)n=(w->active+dx+31)&~31;if(n>MAX_W||w->cap<n/8)return NULL;
 const float*in=w->x;float*tmp=NULL;
 if(dx){tmp=mem(a,(size_t)3*48*n*sizeof(float));memset(tmp,0,(size_t)3*48*n*sizeof(float));for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*n;const float*s=w->x+(size_t)i*w->width;for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)w->active*sizeof(float));}in=tmp;}
 w->n=n/8;w->f=features(a,&w->m->visual,in,n);release(a,tmp);Top*t=mem(a,(size_t)w->n*sizeof(Top));
 for(int i=0;i<w->n;i++){
  const float*x=w->f+(size_t)i*D;w->evals+=cert_top(w->m,x,t+i);w->frames++;
  if(w->verify){Top ref;TopWork tw={&w->m->visual,x,&ref,0,1};beam_logits(&tw);if(ref.blank!=t[i].blank||memcmp(ref.id,t[i].id,sizeof(ref.id))||memcmp(ref.v,t[i].v,sizeof(ref.v)))w->errors++;}
 }
 w->k=prefix_ctc(a,t,w->n,8,w->ids);release(a,t);w->ok=1;return NULL;
}
int neko_v41_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int verify,uint64_t*stats){
 if(!p||!x||!out||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||workers<1||workers>8)return -1;
 int views=active>MAX_W-6?1:4;Cert*m=p;CWork w[4]={0};pthread_t th[4];int start[4]={0};
 for(int i=0;i<views;i++){w[i].m=m;w[i].x=x;w[i].width=width;w[i].active=active;w[i].view=i;w[i].cap=cap;w[i].verify=verify;if(i&&workers>=4&&pthread_create(th+i,NULL,cwork,w+i)==0)start[i]=1;else if(i)cwork(w+i);}
 cwork(w);for(int i=1;i<views;i++)if(start[i])pthread_join(th[i],NULL);
 int n=-1,valid=1;for(int i=0;i<views;i++)if(!w[i].ok)valid=0;
 if(valid){int best=0;double max=-INFINITY;for(int i=0;i<views;i++){int dup=0;for(int j=0;j<i;j++)if(w[i].k==w[j].k&&!memcmp(w[i].ids,w[j].ids,(size_t)w[i].k*sizeof(int)))dup=1;if(dup)continue;double s=0;for(int v=0;v<views;v++)s+=seq_score(&m->visual,w[v].f,w[v].n,w[i].ids,w[i].k);if(s>max){best=i;max=s;}}n=w[best].k;memcpy(out,w[best].ids,(size_t)n*sizeof(int));}
 if(stats){stats[0]=stats[1]=stats[2]=0;for(int i=0;i<views;i++){stats[0]+=w[i].evals;stats[1]+=w[i].frames;stats[2]+=w[i].errors;}}
 for(int i=0;i<views;i++)clear(w[i].a);return n;
}
