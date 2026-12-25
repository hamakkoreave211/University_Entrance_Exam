// V4 research engine: shared subvector codebooks + exact protected characters.
// Reuse V3.5 visual features and CTC only for isolating the classifier redesign.
// The full 18,710-class Q5 matrix is not loaded.
#include "native_ocr_v33.c"
typedef struct {Model visual;int groups,dim,exact;float*cent,*sc,*bias;uint8_t*codes;int16_t*exact_index;int8_t*exact_q;} PQ;
void*neko_v4_open(const char*visual,const char*codebook){
 if(!visual||!codebook)return NULL;Arena*a=arena();if(!a)return NULL;if(setjmp(a->jump)){clear(a);return NULL;}
 PQ*m=mem(a,sizeof(PQ));memset(m,0,sizeof(PQ));m->visual.a=a;load_visual(a,&m->visual,visual,0);
 size_t n;uint8_t*blob=file(a,codebook,&n);REQ(a,n>=28&&!memcmp(blob,"NKP4",4)&&u32(blob+4)==V&&u32(blob+8)==D,"codebook header");
 uint32_t g=u32(blob+12),k=u32(blob+16),e=u32(blob+20),raw=u32(blob+24);
 REQ(a,(g==12||g==20||g==30)&&k==256&&e>=1&&e<=4096,"codebook shape");
 size_t need=6u*V+2u*k*D+(size_t)V*g+(size_t)e*(D+2);
 REQ(a,need==raw,"codebook raw length");
 uint8_t*r=inflate_exact(a,blob+28,n-28,need);release(a,blob);
 m->groups=g;m->dim=D/g;m->exact=e;
 m->sc=mem(a,V*sizeof(float));m->bias=mem(a,V*sizeof(float));
 for(int i=0;i<V;i++){m->sc[i]=half(r+2*i);m->bias[i]=f32(r+2*V+4*i);REQ(a,m->sc[i]>0&&isfinite(m->sc[i])&&isfinite(m->bias[i]),"bad scale/bias");}
 size_t p=6u*V;m->cent=mem(a,256u*D*sizeof(float));for(int i=0;i<256*D;i++){float v=half(r+p+2*i);REQ(a,isfinite(v)&&fabsf(v)<=15.01f,"centroid");m->cent[i]=v;}p+=2u*256*D;
 m->codes=mem(a,(size_t)V*g);memcpy(m->codes,r+p,(size_t)V*g);p+=(size_t)V*g;
 m->exact_index=mem(a,V*sizeof(int16_t));for(int i=0;i<V;i++)m->exact_index[i]=-1;
 for(unsigned i=0;i<e;i++){unsigned id=r[p+2*i]+256u*r[p+2*i+1];REQ(a,id<V&&m->exact_index[id]==-1,"exact id");m->exact_index[id]=i;}p+=2u*e;
 REQ(a,m->exact_index[0]>=0,"blank exact");
 m->exact_q=mem(a,(size_t)e*D);memcpy(m->exact_q,r+p,(size_t)e*D);for(size_t i=0;i<(size_t)e*D;i++)REQ(a,abs(m->exact_q[i])<=15,"exact code");
 release(a,r);return m;
}
void neko_v4_close(void*p){if(p)clear(((PQ*)p)->visual.a);}
const char*neko_v4_label(void*p,int id){return neko_v3_label(p?&((PQ*)p)->visual:NULL,id);}
static float score_pq(const PQ*m,const float*x,const float*table,int id){
 int ex=m->exact_index[id];float d=0;
 if(ex>=0)d=dot(x,m->exact_q+(size_t)ex*D);
 else {const uint8_t*code=m->codes+(size_t)id*m->groups;for(int g=0;g<m->groups;g++)d+=table[g*256+code[g]];}
 return d*m->sc[id]+m->bias[id];
}
static float score_direct(const PQ*m,const float*x,int id){
 int ex=m->exact_index[id];float d=0;
 if(ex>=0)d=dot(x,m->exact_q+(size_t)ex*D);
 else {const uint8_t*code=m->codes+(size_t)id*m->groups;
  for(int g=0;g<m->groups;g++){float v=0;const float*c=m->cent+(g*256+code[g])*m->dim;const float*z=x+g*m->dim;for(int j=0;j<m->dim;j++)v+=z[j]*c[j];d+=v;}
 }
 return d*m->sc[id]+m->bias[id];
}
static void make_table(const PQ*m,const float*x,float*table){
 for(int g=0;g<m->groups;g++)for(int k=0;k<256;k++){float s=0;const float*c=m->cent+(g*256+k)*m->dim;const float*v=x+g*m->dim;for(int j=0;j<m->dim;j++)s+=v[j]*c[j];table[g*256+k]=s;}
}
static void pq_top(const PQ*m,const float*x,const float*table,Top*t){
 for(int k=0;k<TOP_K;k++){t->v[k]=-INFINITY;t->id[k]=0;}
 for(int id=0;id<V;id++){
  float v=score_pq(m,x,table,id);if(!id)t->blank=v;
  if(v<=t->v[TOP_K-1])continue;int k=TOP_K-1;
  while(k>0&&v>t->v[k-1]){t->v[k]=t->v[k-1];t->id[k]=t->id[k-1];k--;}t->v[k]=v;t->id[k]=id;
 }
 float mx=t->v[0];t->blank-=mx;for(int k=0;k<TOP_K;k++)t->v[k]-=mx;
}
typedef struct{PQ*m;const float*x;int width,active,view,cap,ok,n,k;Arena*a;float*f,*table;int ids[FRAME_MAX];} PWork;
static void*pwork(void*ptr){
 PWork*w=ptr;Arena*a=arena();if(!a)return NULL;w->a=a;if(setjmp(a->jump))return NULL;
 int dx=w->view*2,n=w->width;if(w->active+dx>n)n=(w->active+dx+31)&~31;if(n>MAX_W||w->cap<n/8)return NULL;
 const float*in=w->x;float*tmp=NULL;
 if(dx){tmp=mem(a,(size_t)3*48*n*sizeof(float));memset(tmp,0,(size_t)3*48*n*sizeof(float));for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*n;const float*s=w->x+(size_t)i*w->width;for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)w->active*sizeof(float));}in=tmp;}
 w->n=n/8;w->f=features(a,&w->m->visual,in,n);release(a,tmp);
 w->table=mem(a,(size_t)w->m->groups*256*sizeof(float));
 Top*t=mem(a,(size_t)w->n*sizeof(Top));
 for(int i=0;i<w->n;i++){float*table=w->table;const float*x=w->f+(size_t)i*D;make_table(w->m,x,table);pq_top(w->m,x,table,t+i);}
 w->k=prefix_ctc(a,t,w->n,8,w->ids);release(a,t);release(a,w->table);w->table=NULL;w->ok=1;return NULL;
}
static double pq_seq(PWork*w,const int*seq,int k){
 int states=2*k+1,ids[2*FRAME_MAX+1];double a[2*FRAME_MAX+1],b[2*FRAME_MAX+1];
 for(int j=0;j<states;j++){ids[j]=j%2?seq[j/2]:0;a[j]=-INFINITY;}
 a[0]=score_direct(w->m,w->f,0);if(k)a[1]=score_direct(w->m,w->f,ids[1]);
 for(int i=1;i<w->n;i++){
  const float*x=w->f+(size_t)i*D;float blank=score_direct(w->m,x,0);
  for(int j=0;j<states;j++){double s=a[j];if(j)s=logplus(s,a[j-1]);if(j>1&&ids[j]&&ids[j]!=ids[j-2])s=logplus(s,a[j-2]);b[j]=s+(ids[j]?score_direct(w->m,x,ids[j]):blank);}
  memcpy(a,b,(size_t)states*sizeof(double));
 }
 return k?logplus(a[states-1],a[states-2]):a[0];
}
int neko_v4_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers){
 if(!p||!x||!out||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||workers<1||workers>8)return -1;
 int views=active>MAX_W-6?1:4;PQ*m=p;PWork w[4]={0};pthread_t th[4];int start[4]={0};
 for(int i=0;i<views;i++){w[i].m=m;w[i].x=x;w[i].width=width;w[i].active=active;w[i].view=i;w[i].cap=cap;if(i&&workers>=4&&pthread_create(th+i,NULL,pwork,w+i)==0)start[i]=1;else if(i)pwork(w+i);}
 pwork(w);for(int i=1;i<views;i++)if(start[i])pthread_join(th[i],NULL);
 int n=-1,valid=1;for(int i=0;i<views;i++)if(!w[i].ok)valid=0;
 if(valid){int best=0;double max=-INFINITY;for(int i=0;i<views;i++){int dup=0;for(int j=0;j<i;j++)if(w[i].k==w[j].k&&!memcmp(w[i].ids,w[j].ids,(size_t)w[i].k*sizeof(int)))dup=1;if(dup)continue;double s=0;for(int v=0;v<views;v++)s+=pq_seq(w+v,w[i].ids,w[i].k);if(s>max){best=i;max=s;}}n=w[best].k;memcpy(out,w[best].ids,(size_t)n*sizeof(int));}
 for(int i=0;i<views;i++)clear(w[i].a);return n;
}
