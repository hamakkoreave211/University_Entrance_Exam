// V43: one common classifier + one shared dictionary + GRU and TCN visuals.
// Coherent proposals from two independent encoders and frame-level fusion.
// Only image-derived evidence, no ground truth, language model, or gold group.
#include "v49_visual.c"
typedef struct {Arena*a;Model visual[2];int groups,dim,exact;float*cent,*sc,*bias;uint8_t*codes;int16_t*exact_index;int8_t*exact_q;float*l1scale,*biasabs;uint16_t*apids,*exids;int apcount;} Hybrid;
// NKP6: deterministic metadata-sorted class rows, invertible without index asset.
typedef struct {uint32_t key,sub;int original;} RankedRow;
static int ranked_compare(const void*a,const void*b){
 const RankedRow*x=a,*y=b;
 if(x->key!=y->key)return x->key<y->key?-1:1;
 if(x->sub!=y->sub)return x->sub<y->sub?-1:1;
 return (x->original>y->original)-(x->original<y->original);
}
static RankedRow ranked(uint8_t**r,int id,int original,unsigned mode){
 uint32_t sc=(uint32_t)r[0][id]|((uint32_t)r[0][V+id]<<8);
 uint32_t mag=((uint32_t)r[1][id]|((uint32_t)r[1][V+id]<<8)|((uint32_t)r[1][2*V+id]<<16)|((uint32_t)r[1][3*V+id]<<24))&0x7fffffffu;
 RankedRow k={0,0,original};
 if(mode>=1&&mode<=7)k.key=sc>>(mode-1);
 else if(mode==8)k.key=mag;
 else if(mode==9){k.key=mag>>25;k.sub=sc>>6;}
 else if(mode==10){k.key=sc>>5;k.sub=mag>>25;}
 return k;
}
static void load_compact(Arena*a,Hybrid*m,const char*path){
 size_t n;uint8_t*p=file(a,path,&n);
 int v6=n>=72&&!memcmp(p,"NKP6",4);
 REQ(a,n>=72&&(v6||!memcmp(p,"NKP5",4))&&u32(p+4)==V&&u32(p+8)==D,"compact head header");
 uint32_t g=u32(p+12),k=u32(p+16),e=u32(p+20),mode=u32(p+24),count=u32(p+28);
 REQ(a,g==30&&k==256&&e>=3072&&e<=7168&&(!v6?mode<4:(mode<1024&&(mode&15)<=10&&((mode>>4)&15)<=10))&&count==10,"compact head shape");
 size_t pl=((size_t)e*D+7)/8;
 size_t want[10]={2u*V,4u*V,2u*k*D,(V+7u)/8u,(size_t)(V-e)*g,pl,pl,pl,pl,pl};
 uint8_t*r[10];size_t pos=72;
 for(int j=0;j<10;j++){size_t z=u32(p+32+4*j);REQ(a,z&&z<=n-pos,"compact section");r[j]=inflate_exact(a,p+pos,z,want[j]);pos+=z;}
 REQ(a,pos==n,"compact trailing");release(a,p);
 m->groups=g;m->dim=D/g;m->exact=e;
 m->sc=mem(a,V*sizeof(float));m->bias=mem(a,V*sizeof(float));m->cent=mem(a,k*D*sizeof(float));
 m->codes=mem(a,(size_t)V*g);memset(m->codes,0,(size_t)V*g);
 m->exact_index=mem(a,V*sizeof(int16_t));m->exact_q=mem(a,(size_t)e*D);
 for(int i=0;i<V;i++){uint8_t s[2]={r[0][i],r[0][V+i]},b[4]={r[1][i],r[1][V+i],r[1][2*V+i],r[1][3*V+i]};m->sc[i]=half(s);m->bias[i]=f32(b);REQ(a,m->sc[i]>0&&isfinite(m->sc[i])&&isfinite(m->bias[i]),"head metadata");}
 for(unsigned i=0;i<k*D;i++){uint8_t s[2]={r[2][i],r[2][k*D+i]};float v=half(s);REQ(a,isfinite(v)&&fabsf(v)<=15.01f,"head centroid");m->cent[i]=v;}
 int ex=0,ap=0;
 if(v6){
  RankedRow*er=mem(a,(size_t)e*sizeof(*er)),*ar=mem(a,(size_t)(V-e)*sizeof(*ar));
  int*apids=mem(a,(size_t)(V-e)*sizeof(int));
  for(int id=0;id<V;id++){
   if((r[3][id>>3]>>(id&7))&1u){
    REQ(a,ex<(int)e,"exact count");er[ex]=ranked(r,id,ex,(mode>>4)&15);m->exact_index[id]=ex++;
   }else{REQ(a,ap<V-(int)e,"approx count");ar[ap]=ranked(r,id,ap,mode&15);apids[ap++]=id;m->exact_index[id]=-1;}
  }
  REQ(a,ex==(int)e&&ap==V-(int)e&&m->exact_index[0]>=0,"head rank");
  qsort(er,e,sizeof(*er),ranked_compare);qsort(ar,V-e,sizeof(*ar),ranked_compare);
  for(int i=0;i<ap;i++)for(unsigned j=0;j<g;j++)m->codes[(size_t)apids[ar[i].original]*g+j]=r[4][mode&256?(size_t)j*ap+i:(size_t)i*g+j];
  for(int i=0;i<ex;i++)for(int j=0;j<D;j++){
   size_t z=mode&512?(size_t)j*e+i:(size_t)i*D+j;unsigned u=0;
   for(int b=0;b<5;b++)u|=((r[5+b][z>>3]>>(z&7))&1u)<<b;
   REQ(a,u<=30,"exact Q5");m->exact_q[(size_t)er[i].original*D+j]=(int8_t)(u&1?-(int)((u+1)/2):(int)(u/2));
  }
  release(a,er);release(a,ar);release(a,apids);
 }else{
 for(int i=0;i<V;i++)if((r[3][i>>3]>>(i&7))&1u){REQ(a,ex<(int)e,"exact count");m->exact_index[i]=ex++;}
 else{REQ(a,ap<V-(int)e,"approx count");m->exact_index[i]=-1;for(unsigned j=0;j<g;j++)m->codes[(size_t)i*g+j]=r[4][mode&1?(size_t)j*(V-e)+ap:(size_t)ap*g+j];ap++;}
 REQ(a,ex==(int)e&&ap==V-(int)e&&m->exact_index[0]>=0,"head rank");
 for(unsigned i=0;i<e;i++)for(int j=0;j<D;j++){size_t z=mode&2?(size_t)j*e+i:(size_t)i*D+j;unsigned u=0;for(int b=0;b<5;b++)u|=((r[5+b][z>>3]>>(z&7))&1u)<<b;REQ(a,u<=30,"exact Q5");m->exact_q[(size_t)i*D+j]=(int8_t)(u&1?-(int)((u+1)/2):(int)(u/2));}
 }
 m->l1scale=mem(a,e*sizeof(float));m->biasabs=mem(a,e*sizeof(float));
 for(int id=0;id<V;id++){int ex=m->exact_index[id];if(ex<0)continue;int z=0;for(int j=0;j<D;j++)z+=abs(m->exact_q[(size_t)ex*D+j]);m->l1scale[ex]=z*m->sc[id];m->biasabs[ex]=fabsf(m->bias[id]);}
 m->apcount=V-e;m->apids=mem(a,(size_t)m->apcount*sizeof(uint16_t));m->exids=mem(a,e*sizeof(uint16_t));
 for(int id=0,ai=0,ei=0;id<V;id++){if(m->exact_index[id]<0)m->apids[ai++]=(uint16_t)id;else m->exids[ei++]=(uint16_t)id;}
 for(int j=0;j<10;j++)release(a,r[j]);
}
void*neko_v43_open(const char*visual,const char*head){
 if(!visual||!head)return NULL;Arena*a=arena();if(!a)return NULL;if(setjmp(a->jump)){clear(a);return NULL;}
 Hybrid*m=mem(a,sizeof(Hybrid));memset(m,0,sizeof(*m));m->a=a;m->visual[0].a=m->visual[1].a=a;load_joint(a,m->visual,visual);load_compact(a,m,head);return m;
}
void neko_v43_close(void*p){if(p)clear(((Hybrid*)p)->a);}
const char*neko_v43_label(void*p,int id){return p&&id>=0&&id<V?((Hybrid*)p)->visual[0].labels[id]:NULL;}
int neko_v43_exact_count(void*p){return p?((Hybrid*)p)->exact:0;}
int neko_v43_scores(void*p,const float*x,float*out,int cap); // Audit-only classifier comparison.
static float score(const Hybrid*m,const float*x,const float*table,int id){
 int ex=m->exact_index[id];float d=0;
 if(ex>=0)d=dot(x,m->exact_q+(size_t)ex*D);
 else{const uint8_t*code=m->codes+(size_t)id*m->groups;for(int g=0;g<m->groups;g++)d+=table[g*256+code[g]];}
 return d*m->sc[id]+m->bias[id];
}
static float direct(const Hybrid*m,const float*x,int id){
 int ex=m->exact_index[id];float d=0;
 if(ex>=0)d=dot(x,m->exact_q+(size_t)ex*D);
 else{const uint8_t*code=m->codes+(size_t)id*m->groups;for(int g=0;g<m->groups;g++){float v=0;const float*c=m->cent+(g*256+code[g])*m->dim;const float*z=x+g*m->dim;for(int j=0;j<m->dim;j++)v+=z[j]*c[j];d+=v;}}
 return d*m->sc[id]+m->bias[id];
}
static void table_make(const Hybrid*m,const float*x,float*t){
 for(int g=0;g<m->groups;g++)for(int k=0;k<256;k++){float s=0;const float*c=m->cent+(g*256+k)*m->dim,*v=x+g*m->dim;for(int j=0;j<m->dim;j++)s+=v[j]*c[j];t[g*256+k]=s;}
}
// Vectorize independent centroids; retain the scalar multiplication and addition order.
static void table_fast(const Hybrid*m,const float*x,float*t){
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
 for(int g=0;g<30;g++){const float*v=x+4*g,*c=m->cent+1024*g;for(int k=0;k<256;k+=4){float32x4x4_t a=vld4q_f32(c+4*k);float32x4_t z=vdupq_n_f32(0);for(int j=0;j<4;j++)z=vaddq_f32(z,vmulq_n_f32(a.val[j],v[j]));vst1q_f32(t+256*g+k,z);}}
#elif defined(__SSE2__)
 for(int g=0;g<30;g++){const float*v=x+4*g,*c=m->cent+1024*g;for(int k=0;k<256;k+=4){__m128 a=_mm_loadu_ps(c+4*k),b=_mm_loadu_ps(c+4*k+4),d=_mm_loadu_ps(c+4*k+8),e=_mm_loadu_ps(c+4*k+12);_MM_TRANSPOSE4_PS(a,b,d,e);__m128 z=_mm_setzero_ps();z=_mm_add_ps(z,_mm_mul_ps(a,_mm_set1_ps(v[0])));z=_mm_add_ps(z,_mm_mul_ps(b,_mm_set1_ps(v[1])));z=_mm_add_ps(z,_mm_mul_ps(d,_mm_set1_ps(v[2])));z=_mm_add_ps(z,_mm_mul_ps(e,_mm_set1_ps(v[3])));_mm_storeu_ps(t+g*256+k,z);}}
#else
 table_make(m,x,t);
#endif
}
int neko_v43_scores(void*p,const float*x,float*out,int cap){if(!p||!x||!out||cap<V)return -1;Hybrid*m=p;for(int i=0;i<V;i++)out[i]=direct(m,x,i);return V;}
static void top_init(Top*t){for(int k=0;k<TOP_K;k++){t->v[k]=-INFINITY;t->id[k]=0;}}
static void top_insert(Top*t,int id,float v){
 if(!id)t->blank=v;if(v<=t->v[TOP_K-1])return;int k=TOP_K-1;
 while(k>0&&v>t->v[k-1]){t->v[k]=t->v[k-1];t->id[k]=t->id[k-1];k--;}t->v[k]=v;t->id[k]=(uint16_t)id;
}
static void top_norm(Top*t){float mx=t->v[0];t->blank-=mx;for(int k=0;k<TOP_K;k++)t->v[k]-=mx;}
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
// Screen only exact protected classes using the V41 conservative bound.
 // All approximate classes still use their unchanged codebook scores.
 // All winning exact-class scores are recomputed in the original FP32.
static void pq_reference(const Hybrid*m,const float*x,float*table,Top*t,int fast){
 table_make(m,x,table);top_init(t);float maxabs=0;
 if(fast){for(int j=0;j<D;j++){if(!isfinite(x[j])||fabsf(x[j])>1e10f){fast=0;break;}maxabs=fmaxf(maxabs,fabsf(x[j]));}if(maxabs<1e-10f)fast=0;}
 int16_t qx[D];float qs=0,error=0;
 if(fast){double maxerr=0;qs=maxabs/32760.f;for(int j=0;j<D;j++){int v=(int)lrintf(x[j]/qs);if(v>32760)v=32760;if(v<-32760)v=-32760;qx[j]=(int16_t)v;double d=fabs((double)x[j]-(double)v*(double)qs);if(d>maxerr)maxerr=d;}error=(float)(maxerr+1e-4*(double)maxabs);}
 for(int id=0;id<V;id++){
  int ex=m->exact_index[id];if(fast&&id&&ex>=0){
   float approx=(float)idot(qx,m->exact_q+(size_t)ex*D)*qs*m->sc[id]+m->bias[id];
   float upper=approx+error*m->l1scale[ex]+1e-4f*(fabsf(approx)+m->biasabs[ex]+1.f);
   if(isfinite(upper)&&upper<t->v[TOP_K-1])continue;
  }
  top_insert(t,id,score(m,x,table,id));
 }top_norm(t);
}
// Approximate-class pass before protected-class pass improves the bound.
 // Tie order is explicitly score descending, class ID ascending.
static void top_ordered(Top*t,int id,float v){
 if(!id)t->blank=v;
 int k=TOP_K-1;
 if(v<t->v[k]||(v==t->v[k]&&id>=t->id[k]))return;
 while(k>0&&(v>t->v[k-1]||(v==t->v[k-1]&&id<t->id[k-1]))){t->v[k]=t->v[k-1];t->id[k]=t->id[k-1];k--;}
 t->v[k]=v;t->id[k]=(uint16_t)id;
}
static void pq_top(const Hybrid*m,const float*x,float*table,Top*t,int fast){
 if(!fast){pq_reference(m,x,table,t,0);return;}
 float maxabs=0;for(int j=0;j<D;j++){if(!isfinite(x[j])||fabsf(x[j])>1e10f){pq_reference(m,x,table,t,0);return;}maxabs=fmaxf(maxabs,fabsf(x[j]));}
 if(maxabs<1e-10f){pq_reference(m,x,table,t,0);return;}
 table_fast(m,x,table);top_init(t);top_ordered(t,0,score(m,x,table,0));
 int i=0;
 // Independent accumulators expose instruction-level parallelism without reassociation.
 for(;i+4<=m->apcount;i+=4){
  int a=m->apids[i],b=m->apids[i+1],c=m->apids[i+2],d=m->apids[i+3];
  const uint8_t*p=m->codes+(size_t)a*30,*q=m->codes+(size_t)b*30,*r=m->codes+(size_t)c*30,*s=m->codes+(size_t)d*30;
  float u=0,v=0,w=0,z=0;
  for(int g=0;g<30;g++){const float*tg=table+g*256;u+=tg[p[g]];v+=tg[q[g]];w+=tg[r[g]];z+=tg[s[g]];}
  top_ordered(t,a,u*m->sc[a]+m->bias[a]);top_ordered(t,b,v*m->sc[b]+m->bias[b]);top_ordered(t,c,w*m->sc[c]+m->bias[c]);top_ordered(t,d,z*m->sc[d]+m->bias[d]);
 }
 for(;i<m->apcount;i++){int id=m->apids[i];top_ordered(t,id,score(m,x,table,id));}
 int16_t qx[D];float qs=maxabs/32760.f;double maxerr=0;
 for(int j=0;j<D;j++){int v=(int)lrintf(x[j]/qs);if(v>32760)v=32760;if(v<-32760)v=-32760;qx[j]=(int16_t)v;double d=fabs((double)x[j]-(double)v*(double)qs);if(d>maxerr)maxerr=d;}
 float error=(float)(maxerr+1e-4*(double)maxabs);
 for(i=1;i<m->exact;i++){
  int id=m->exids[i],ex=m->exact_index[id];
  float approx=(float)idot(qx,m->exact_q+(size_t)ex*D)*qs*m->sc[id]+m->bias[id];
  float upper=approx+error*m->l1scale[ex]+1e-4f*(fabsf(approx)+m->biasabs[ex]+1.f);
  if(isfinite(upper)&&upper<t->v[TOP_K-1])continue;
  top_ordered(t,id,score(m,x,table,id));
 }
 top_norm(t);
}
// Audit only: expose the prior fast classifier and the new classifier to the same inputs.
int neko_v51_bench_top(void*p,const float*x,int frames,int old,float*out){
 if(!p||!x||frames<1||!out)return -1;Hybrid*m=p;float*tab=malloc((size_t)m->groups*256*sizeof(float));if(!tab)return -1;
 for(int i=0;i<frames;i++){Top a;if(old)pq_reference(m,x+(size_t)i*D,tab,&a,1);else pq_top(m,x+(size_t)i*D,tab,&a,1);out[i]=a.blank+a.v[0]+a.id[0];}free(tab);return frames;
}
int neko_v43_verify_top(void*p,const float*x,int frames){
 if(!p||!x||frames<1||frames>FRAME_MAX)return -1;Hybrid*m=p;float*tab=malloc((size_t)m->groups*256*sizeof(float));if(!tab)return -1;int errors=0;
 for(int i=0;i<frames;i++){Top a,b;pq_top(m,x+(size_t)i*D,tab,&a,0);pq_top(m,x+(size_t)i*D,tab,&b,1);if(a.blank!=b.blank||memcmp(a.id,b.id,sizeof(a.id))||memcmp(a.v,b.v,sizeof(a.v)))errors++;}
 free(tab);return errors;
}
// Union of two top-8 lists (plus blank), scored with both encoders. This is
// a proposal, not a claim that the union contains the full averaged top-8.
// Duplicates sorted by ID to make ties deterministic.
static void fused_top(const Hybrid*m,const float*x,const float*y,const Top*a,const Top*b,Top*out){
 int ids[2*TOP_K+1],n=1;ids[0]=0;
 for(int k=0;k<2*TOP_K;k++){int id=k<TOP_K?a->id[k]:b->id[k-TOP_K],j=0;while(j<n&&ids[j]<id)j++;if(j<n&&ids[j]==id)continue;memmove(ids+j+1,ids+j,(size_t)(n-j)*sizeof(int));ids[j]=id;n++;}
 top_init(out);for(int j=0;j<n;j++){int id=ids[j];top_insert(out,id,.5f*direct(m,x,id)+.5f*direct(m,y,id));}top_norm(out);
}
enum {STATES=2*FRAME_MAX+1,MAXH=12,MODES=8};
typedef struct {int len,ids[FRAME_MAX],sources;double s[2];} Hyp;
typedef struct {Hybrid*m;const float*x;int width,active,view,cap,n,ok,fast,verify,errors;Arena*a;float*f[2];Hyp h[3];double confidence[2];} Work;
static void* worker(void*ptr){
 Work*w=ptr;Arena*a=arena();if(!a)return NULL;w->a=a;if(setjmp(a->jump))return NULL;
 int dx=w->view*2,n=w->width;if(w->active+dx>n)n=(w->active+dx+31)&~31;if(n>MAX_W||n/8>w->cap)return NULL;
 const float*in=w->x;float*tmp=NULL;if(dx){tmp=mem(a,(size_t)3*48*n*sizeof(float));memset(tmp,0,(size_t)3*48*n*sizeof(float));for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*n;const float*s=w->x+(size_t)i*w->width;for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)w->active*sizeof(float));}in=tmp;}
 w->n=n/8;Top*t[3];for(int i=0;i<3;i++)t[i]=mem(a,(size_t)w->n*sizeof(Top));
 float*tab=mem(a,(size_t)w->m->groups*256*sizeof(float));
 for(int i=0;i<2;i++){
  w->f[i]=features(a,w->m->visual+i,in,n);double conf=0;int nonblank=0;
  for(int j=0;j<w->n;j++){const float*f=w->f[i]+(size_t)j*D;pq_top(w->m,f,tab,t[i]+j,w->fast);if(t[i][j].id[0]){conf+=(double)t[i][j].v[0]-t[i][j].v[1];nonblank++;}if(w->verify){Top ref;pq_top(w->m,f,tab,&ref,0);if(ref.blank!=t[i][j].blank||memcmp(ref.id,t[i][j].id,sizeof(ref.id))||memcmp(ref.v,t[i][j].v,sizeof(ref.v)))w->errors++;}}
  w->confidence[i]=nonblank?conf/nonblank:-1;
 }
 release(a,tmp);release(a,tab);
 for(int j=0;j<w->n;j++)fused_top(w->m,w->f[0]+(size_t)j*D,w->f[1]+(size_t)j*D,t[0]+j,t[1]+j,t[2]+j);
 for(int i=0;i<3;i++){w->h[i].len=prefix_ctc(a,t[i],w->n,8,w->h[i].ids);w->h[i].sources=1<<i;release(a,t[i]);}
 w->ok=1;return NULL;
}
static double seq_cached(const float*table,int count,const int*map,int frames,const Hyp*h){
 int states=2*h->len+1,ids[STATES],need[STATES];double aa[STATES],bb[STATES],*a=aa,*b=bb;
 for(int j=0;j<states;j++){ids[j]=j%2?map[h->ids[j/2]]:0;a[j]=-INFINITY;}
 // Exact minimum number of transitions needed to reach an accepting state.
 // States outside this backward-reachable band cannot contribute to either
 // terminal path sum. No numeric approximation or change to log-add order.
 for(int j=states-1;j>=0;j--){
  if(j>=states-2)need[j]=0;
  else {int v=need[j+1];if(j+2<states&&ids[j+2]&&ids[j+2]!=ids[j]&&need[j+2]<v)v=need[j+2];need[j]=1+v;}
 }
 a[0]=table[0];if(h->len)a[1]=table[ids[1]];
 int hi=h->len?1:0,lo=0;
 while(lo<=hi&&need[lo]>frames-1)lo++;
 if(lo>hi)return -INFINITY;
 for(int i=1;i<frames;i++){
  const float*x=table+(size_t)i*count;int next=hi+2;if(next>=states)next=states-1;
  int start=lo;while(start<=next&&need[start]>frames-1-i)start++;
  if(start>next)return -INFINITY;
  for(int j=start;j<=next;j++){
   double s=j>=lo&&j<=hi?a[j]:-INFINITY;
   if(j&&j-1>=lo&&j-1<=hi)s=logplus(s,a[j-1]);
   if(j>1&&ids[j]&&ids[j]!=ids[j-2]&&j-2>=lo&&j-2<=hi)s=logplus(s,a[j-2]);
   b[j]=s+x[ids[j]];
  }
  double*t=a;a=b;b=t;lo=start;hi=next;
 }
 if(!h->len)return a[0];
 return logplus(states-1>=lo&&states-1<=hi?a[states-1]:-INFINITY,states-2>=lo&&states-2<=hi?a[states-2]:-INFINITY);
}
static int same(const Hyp*a,const Hyp*b){return a->len==b->len&&!memcmp(a->ids,b->ids,(size_t)a->len*sizeof(int));}
// Mode 0/1 = independent GRU / TCN original hypotheses; 2..4 = joint score
// weights TCN .25/.5/.75; 5 = frame-fused-only proposals, rescored jointly;
// 6 = strongest joint score with per-glyph length prior (.5); 7 = joint
// score with conservative preference to GRU and no candidate worse under GRU.
int neko_v43_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,int verify,int*lens,double*margin,int*stats){
 if(!p||!x||!out||!lens||!margin||!stats||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||cap>FRAME_MAX||workers<1||workers>8)return -1;
 Hybrid*m=p;int views=active>(width<=2048?2048:MAX_W)-6?1:4;Work w[4]={0};pthread_t threads[4];int start[4]={0};
 for(int i=0;i<views;i++){w[i].m=m;w[i].x=x;w[i].width=width;w[i].active=active;w[i].view=i;w[i].cap=cap;w[i].fast=fast;w[i].verify=verify;if(i&&workers>=4&&pthread_create(threads+i,NULL,worker,w+i)==0)start[i]=1;else if(i)worker(w+i);}
 worker(w);for(int i=1;i<views;i++)if(start[i])pthread_join(threads[i],NULL);
 int ok=1;for(int i=0;i<views;i++)if(!w[i].ok)ok=0;
 if(ok){
  Hyp*hs[MAXH];int n=0;for(int s=0;s<3;s++)for(int v=0;v<views;v++){Hyp*h=&w[v].h[s];int j=0;while(j<n&&!same(h,hs[j]))j++;if(j==n)hs[n++]=h;else hs[j]->sources|=h->sources;}
  int*map=calloc(V,sizeof(int));int*ids=malloc(V*sizeof(int));if(!map||!ids)ok=0;
  if(ok){int count=1;ids[0]=0;for(int i=0;i<n;i++){hs[i]->s[0]=hs[i]->s[1]=0;for(int j=0;j<hs[i]->len;j++){int id=hs[i]->ids[j];if(id&&!map[id]){map[id]=count;ids[count++]=id;}}}
   for(int v=0;v<views&&ok;v++)for(int model=0;model<2&&ok;model++){
    float*tab=malloc((size_t)w[v].n*count*sizeof(float));if(!tab){ok=0;break;}
    for(int j=0;j<w[v].n;j++)for(int k=0;k<count;k++)tab[(size_t)j*count+k]=direct(m,w[v].f[model]+(size_t)j*D,ids[k]);
    for(int j=0;j<n;j++)hs[j]->s[model]+=seq_cached(tab,count,map,w[v].n,hs[j]);free(tab);
   }
   stats[0]=n;stats[1]=count;stats[2]=views;stats[3]=0;stats[4]=0;for(int v=0;v<views;v++){stats[3]+=w[v].errors;stats[4]+=2*w[v].n;}
   int best[MODES]={0};double bests[MODES];for(int k=0;k<MODES;k++)bests[k]=-INFINITY;
   if(ok){
    for(int k=0;k<MODES;k++){
     double wa=k==0?1:k==1?0:k==2||k==7?.75:k==4?.25:.5;
     int any=0;for(int i=0;i<n;i++){
      if((k==0&&!(hs[i]->sources&1))||(k==1&&!(hs[i]->sources&2))||(k==5&&!(hs[i]->sources&4)))continue;
      if(k==7&&hs[i]->s[0]<hs[best[0]]->s[0])continue;
      // Avoid 0 * negative infinity on impossible alignments.
      double q=wa==1?hs[i]->s[0]:wa==0?hs[i]->s[1]:wa*hs[i]->s[0]+(1-wa)*hs[i]->s[1];
      if(k==6)q+=.5*views*hs[i]->len;
      if(!any||q>bests[k]){any=1;bests[k]=q;best[k]=i;}
     }
     int j=best[k];lens[k]=hs[j]->len;memcpy(out+(size_t)cap*k,hs[j]->ids,(size_t)lens[k]*sizeof(int));
     double old=wa==1?hs[best[0]]->s[0]:wa==0?hs[best[0]]->s[1]:wa*hs[best[0]]->s[0]+(1-wa)*hs[best[0]]->s[1];
     if(k==6)old+=.5*views*hs[best[0]]->len;
     margin[k]=isfinite(bests[k])&&isfinite(old)?(bests[k]-old)/views:0;
    }
   }
  }
  free(map);free(ids);
 }
 for(int i=0;i<views;i++)clear(w[i].a);return ok?0:-1;
}

// V44: expose the same diverse hypotheses with phase votes; optionally validate
// first phase agreement and stop before computing remaining three phases.
// Parameters derived from development rows only; no subject or reference input.
static int phase_agree(const Work*w){
 return w->h[0].len>=4&&same(&w->h[0],&w->h[1])&&same(&w->h[0],&w->h[2]);
}
static void prepare_work(Work*w,Hybrid*m,const float*x,int width,int active,int cap,int view,int fast){
 memset(w,0,sizeof(*w));w->m=m;w->x=x;w->width=width;w->active=active;w->view=view;w->cap=cap;w->fast=fast;
}
// Score table metadata: two raw sequence scores per phase average, then phase
// votes by GRU, TCN, fused. Return count; info[0]=agreement, [1]=confidence,
// [2]=early bypass, [3]=phase count computed.
int neko_v44_choose(const int*,const double*,int,int,double,double,double,int,int);
typedef struct {void*bank;int*results;int n;double weight,length,vote;int restrict_fused,guard,unknown_only;float*symbols;uint8_t*symbol_valid;int strict_symbols;} LocalAudit;
static void aligned_inspect(Hybrid*,const Work*,const float*,int,int,const int*,int,LocalAudit*);
static void symbol_strict(Hybrid*,const Work*,const float*,int,int,int*,int);
static void symbol_collect(Hybrid*,const Work*,const float*,int,int,const int*,int,float*,uint8_t*);
static int candidates_impl(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,
                        int*lens,double*meta,double*info,LocalAudit*audit){
 if(!p||!x||!out||!lens||!meta||!info||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||cap>FRAME_MAX||workers<1||workers>8)return -1;
 Hybrid*m=p;int views=active>(width<=2048?2048:MAX_W)-6?1:4;Work w[4]={0};pthread_t threads[4];int start[4]={0},n=-1;
 for(int v=0;v<views;v++)prepare_work(w+v,m,x,width,active,cap,v,fast);
 int staged=isfinite(threshold)&&views>1;
 if(staged){worker(w);if(!w[0].ok)goto done;double conf=fmin(w[0].confidence[0],w[0].confidence[1]);
  if(phase_agree(w)&&conf>=threshold){
   lens[0]=w[0].h[0].len;memcpy(out,w[0].h[0].ids,(size_t)lens[0]*sizeof(int));
   info[0]=1;info[1]=conf;info[2]=1;info[3]=1;
   for(int i=0;i<5;i++)meta[i]=0;meta[2]=meta[3]=meta[4]=1;
   n=1;goto done;
  }
 }
 for(int v=1;v<views;v++){if(workers>=4&&pthread_create(threads+v,NULL,worker,w+v)==0)start[v]=1;else worker(w+v);}
 if(!staged)worker(w);
 for(int v=1;v<views;v++)if(start[v])pthread_join(threads[v],NULL);
 for(int v=0;v<views;v++)if(!w[v].ok)goto done;
 info[0]=phase_agree(w);info[1]=fmin(w[0].confidence[0],w[0].confidence[1]);info[2]=0;info[3]=views;
 Hyp*hs[MAXH];int votes[MAXH][3]={{0}};int count=0;
 for(int s=0;s<3;s++)for(int v=0;v<views;v++){
  Hyp*h=&w[v].h[s];int j=0;while(j<count&&!same(h,hs[j]))j++;
  if(j==count){hs[count++]=h;}votes[j][s]++;
 }
 int*map=calloc(V,sizeof(int));int*ids=malloc(V*sizeof(int));
 if(!map||!ids){free(map);free(ids);goto done;}
 int chars=1;ids[0]=0;
 for(int i=0;i<count;i++){hs[i]->s[0]=hs[i]->s[1]=0;for(int j=0;j<hs[i]->len;j++){int id=hs[i]->ids[j];if(id&&!map[id]){map[id]=chars;ids[chars++]=id;}}}
 int ok=1;
 for(int v=0;v<views&&ok;v++)for(int model=0;model<2&&ok;model++){
  float*tab=malloc((size_t)w[v].n*chars*sizeof(float));if(!tab){ok=0;break;}
  for(int j=0;j<w[v].n;j++)for(int k=0;k<chars;k++)tab[(size_t)j*chars+k]=direct(m,w[v].f[model]+(size_t)j*D,ids[k]);
  for(int i=0;i<count;i++)hs[i]->s[model]+=seq_cached(tab,chars,map,w[v].n,hs[i]);free(tab);
 }
 free(map);free(ids);if(!ok)goto done;
 for(int i=0;i<count;i++){lens[i]=hs[i]->len;memcpy(out+(size_t)i*cap,hs[i]->ids,(size_t)lens[i]*sizeof(int));
  meta[5*i]=hs[i]->s[0]/views;meta[5*i+1]=hs[i]->s[1]/views;for(int s=0;s<3;s++)meta[5*i+2+s]=votes[i][s];}
 n=count;
done:
 if(audit&&n>0){
  int selected=info[2]?0:neko_v44_choose(lens,meta,n,(int)info[3],audit->weight,audit->length,audit->vote,audit->restrict_fused,audit->guard);
  if(selected>=0){audit->n=lens[selected];aligned_inspect(m,w,x,width,active,out+(size_t)selected*cap,lens[selected],audit);if(audit->symbols&&audit->symbol_valid)symbol_collect(m,w,x,width,active,out+(size_t)selected*cap,lens[selected],audit->symbols,audit->symbol_valid);if(audit->strict_symbols)symbol_strict(m,w,x,width,active,out+(size_t)selected*cap,lens[selected]);}
 }
 for(int v=0;v<views;v++)clear(w[v].a);return n;
}
int neko_v44_candidates(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,int*lens,double*meta,double*info){
 return candidates_impl(p,x,width,active,out,cap,workers,fast,threshold,lens,meta,info,NULL);
}
// Pure image-derived candidate selection. Restrict to fused proposals if
// restrict_fused, otherwise consider all. The prior GRU and V43 choices are
// reconstructed using the same ordering; no model weights are altered.
int neko_v44_choose(const int*lens,const double*meta,int n,int views,double weight,double length,double vote,int restrict_fused,int guard){
 if(!lens||!meta||n<1||n>MAXH||views<1||views>4||weight<0||weight>1||!isfinite(length)||!isfinite(vote))return -1;
 int gru=-1,prior=-1,best=-1;double b=-INFINITY,g=-INFINITY,h=-INFINITY;
 for(int i=0;i<n;i++){const double*z=meta+i*5;double y=.5*z[0]+.5*z[1];if(z[2]>0&&(gru<0||z[0]>g)){gru=i;g=z[0];}if(z[4]>0&&(prior<0||y>h)){prior=i;h=y;}}
 if(gru<0||prior<0)return -1;
 double base=.5*meta[5*gru]+.5*meta[5*gru+1];
 if(isfinite(h)&&isfinite(base)&&h<base)prior=gru;
 for(int i=0;i<n;i++){const double*z=meta+5*i;if(restrict_fused&&z[4]<=0)continue;
  double q=weight==1?z[0]:weight==0?z[1]:weight*z[0]+(1-weight)*z[1];q+=length*lens[i]+vote*(z[2]+z[3]+z[4])/views;
  if(best<0||q>b){best=i;b=q;}
 }
 if(best<0)return prior;
 if(guard==1){double q=.5*meta[5*best]+.5*meta[5*best+1],r=.5*meta[5*prior]+.5*meta[5*prior+1];if(q<r)return prior;}
 if(guard==2){const double*z=meta+5*best,*r=meta+5*prior;if(z[0]<r[0]&&z[1]<r[1])return prior;}
 return best;
}
int neko_v44_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int fast,
                    double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 if(!early||!out||cap<1||cap>FRAME_MAX)return -1;
 int cand[MAXH*FRAME_MAX],lens[MAXH];double meta[MAXH*5],info[4];int n=neko_v44_candidates(p,x,width,active,cand,cap,workers,fast,threshold,lens,meta,info);
 if(n<1)return -1;
 *early=(int)info[2];int i=*early?0:neko_v44_choose(lens,meta,n,(int)info[3],weight,length,vote,restrict_fused,guard);
 if(i<0)return -1;memcpy(out,cand+(size_t)i*cap,(size_t)lens[i]*sizeof(int));return lens[i];
}

#include "v48_local_align.inc"
#include "v49_symbols.inc"

#include "v49_strict.inc"
